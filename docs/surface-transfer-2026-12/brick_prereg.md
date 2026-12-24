# Pre-registration: does the model reject valid brick because its training targets do?

Written 2026-12-23, before any training run of this experiment. Diagnostic only: **no result here is a reason to ship**.

**Why.** Training holds 242 `incorrect` and 95 `correct` SurfaceProblem rows tagged brick/cobblestone. Of the 236
rejected by volunteers, 68 also have an expert vote, and 57 of those experts agreed with the label. For non-brick
rows it is 24 of 402. The labelling guide says brick should be labelled. On the 51 brick test labels that experts
agreed with, the round-3 model rejects 33.

**Arms** (`brick_arms.py`, seed 20261223; rows removed after the round-3 selection; test rows untouched):
- `drop`: removes the 225 train and 57 val brick rows that volunteers rejected and no expert rejected.
- `control`: removes the same number of volunteer-rejected non-brick rows, matched on split and city where possible.
- `baseline`: the five existing `baseline-rerun` runs (seeds 42-46, same code, commit 9dace0c), same seeds used.
Split sha256: drop `9cae1f06...`, control `207ef972...`. Seeds 42, 43, 44, all else as the baseline recipe. No flip arm.

**Primary.** Share of the 51 expert-valid brick test labels (33 familiar, 18 unseen) that are rejected. Each run's
threshold is set so that it rejects the same share of the non-brick rows in the full round-3 val split as the
same-seed baseline does at p(incorrect) > 0.5. PASS needs all three:
1. mean over seeds of (drop - baseline) at or below -0.20, and negative on every seed;
2. mean over seeds of (drop - control) at or below -0.15;
3. guard: mean within-city AUC on non-brick rows, against the volunteer target, falls by no more than 0.01 from
   baseline on both the familiar and the unseen test rows.
Fewer than three finished seeds: reported as incomplete, with no verdict.

**Read as.** PASS: the brick rejection is learned from the targets. FAIL on 1: it is not explained by the tagged rows.
FAIL on 2 only: any loss of `incorrect` rows does it.

**Reported, never decisive.** The 18 unseen rows alone; brick outside the one deployment that supplies most of the
training rows; the three expert-rejected brick rows; unseen AUC against the volunteer target (its brick targets are
suspect, so it may well fall) and against experts' votes.

**Known limits.** Part of the effect is mechanical: removing "brick = incorrect" rows should lower brick scores. The
control handles the smaller class only. Three expert-rejected brick rows cannot show whether the model starts
accepting bad brick labels; that needs new expert ratings. I had seen all baseline numbers above before writing this.
Expert votes choose which rows `drop` spares (11 train rows) and score the outcome; they set no threshold.
