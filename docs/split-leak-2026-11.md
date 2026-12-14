# The panorama leak in isolation (November 2026)

**Status (2026-11-29): Stages 0–2 have run; the rule reads "not shown" for the leak and "unresolved, upper
bound +0.0094" for the inflation** ([Results](#results)). This
page is the design and the pre-registered rule for the remaining item of
[#3](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/3). It went in with the code
(`analysis/split_leak.py`, its job files and tests) before any job ran. Stage 0's three planning figures are below
([Stage 0 figures](#stage-0-figures)), committed before any Stage 1 job starts. Jon decided J1–J3 on 2026-11-26
([Decisions](#decisions-jon-2026-11-26)). Results, with sha256s, job ids and the commit, are below.

## Question

The 2025-08 models were trained on a file-level split. Labels of one panorama could sit in train and in test, and
so could two labels of one physical feature seen from adjacent panoramas. Round 3 splits by panorama and merges
groups within 3 m (`split_data.py`). How much did the file-level split inflate test numbers, with everything else
(crops, labels, recipe) held fixed?

## Why the design looks like this

- Round 3's test sets are small. CurbRamp has 1,479 test rows on 1,319 panoramas, and its test AUC interval is
  about ±0.009. Only the minority of rows in multi-label groups can leak at all.
- An independent label-level re-split would compare two different small test sets, and sampling noise would swamp
  the leak.
- So the leaky split is a minimal change to the production split. The confirmatory test is a randomised contrast
  inside the leaky model, which needs no second arm.

## Design

### The leaky split: a coupled permutation

`make-split` recomputes the grouped split with `split_data.assign_splits` (same manifest, same rawLabels
coordinates, seed 42, the same held-out deployments, the 3 m merge) and stops unless the result equals round 3's
`split.csv` byte for byte. It then permutes the split labels among the rows of multi-member groups (a shared
panorama or a 3 m chain), within each class, across the whole label type.

- `test_heldout` is row-identical to the grouped split.
- Every row in a single-label group keeps its split.
- Per-split row counts and class balance are exactly equal in both arms.
- Per-deployment class shares are not held equal, as in a real file-level split. `check` reports only an aggregate
  of the shift (largest and median absolute per-deployment change in incorrect share, and a χ² test of deployment ×
  split per class), with no deployment column.
- The permutation has its own random stream, `default_rng(SeedSequence([seed, SCATTER_TAG]))`, never the
  `default_rng(seed)` stream that `assign_splits` uses.

The leaky file adds `split_mode` (`label_level`), `split_grouped` and `split_group` (the merged group key) before
`split`. It is written under the run directory on scratch, never next to the production split, and never enters
the repo. `fine_tune_classifier.py` records `split_mode` in `training_run.json` and refuses to train a marked split
into `<Type>/dinov2/`. `publish_to_hf.py` refuses a model that records `split_mode`, and refuses any `split.csv`
with a panorama in two of its four splits (no marker needed).

### Exposure

- A val or test row is **exposed** when a *direct* companion is in the leaky train split: a label on the same
  `pano_id`, or one within 3 m of the row itself (`split_data.haversine_m`, the split's own distance).
- k is the row's number of direct companions. The strata are k = 1, 2, 3+.
- A row whose only train companions are further along a merged chain is **chain-only**, a separate descriptive
  class.
- The merged group is used only as the bootstrap cluster.

`check` compares the exposed val/test rows with the iid expectation, the sum of 1 − 0.3^k over val/test rows
with k ≥ 1. It stops when the count falls under 90% of that.

### Arms and seeds (J1 decided 2026-11-26)

| | Label-level arm (L) | Grouped arm (G) |
|---|---|---|
| Split | one leaky file per training seed (scatter seed = training seed) | round 3's `split.csv` (seed 42) |
| Seeds | 42 (Stage 1), then 43 and 44 (Stage 2) | the stored round-3 runs for 42/43/44 (J1: no fresh G arm) |
| Recipe | round 3 unchanged: DINOv2-L, 25 epochs, best by val macro-F1, hard targets | same |
| Weights | always deleted after scoring | deleted after scoring if fresh |

The inference is conditional on the production grouped split.

### What is measured

Each model scores its own val, test and `test_heldout` rows.

**Confirmatory: the exposure contrast inside the L models (test rows only).**

- The permutation randomises which multi-member rows get a companion in train, so exposed against unexposed rows
  inside one model is a causal estimate. It needs no grouped arm.
- Estimand: exposed minus unexposed error rate at 0.5, stratified by k (1, 2, 3+). Mean true-class probability is
  the second metric; per-stratum AUC is descriptive.
- Strata are pooled with Cochran–Mantel–Haenszel weights, n_exp · n_unexp / (n_exp + n_unexp), over k, seeds and
  the five types. A stratum with fewer than 30 unexposed rows is left blank, and the results table says which.
- Descriptive extensions: per type; same-panorama against nearby-only companions; same-class against
  opposite-class companions; chain-only rows; the same contrast on val (which chose the checkpoint).

**The number the issue asks for: inflation.**

- Per type: mean over seeds of AUC(L on L test) − AUC(G on G test), and the same for val. Pooled: the
  macro-average of the five.
- The multi-member part of test is a different row set in each arm, so the comparison is unpaired where it
  matters. The report also gives (Δ on the multi-member part) × (its share of test).

**Secondary.**

- Held-out paired Δ (L − G on identical `test_heldout` rows): does a file-level split also cost true
  generalisation?
- Singleton test rows, paired Δ.
- Gap of gaps: (AUC_L,test − AUC_L,heldout) − (AUC_G,test − AUC_G,heldout).
- Macro-F1 and balanced accuracy at 0.5; best-epoch val macro-F1.
- Operational: the threshold reaching precision 0.92 for Agree on each arm's own val, and the precision it
  realises on `test_heldout`. (Since the 2026-11-29 review the threshold is taken among Agree verdicts only; see
  [Corrections](#corrections-after-review-2026-11-29).)
- Slices: type × severity and type × tag per arm on its own test rows, with each arm's training counts, and the
  paired slice deltas on `test_heldout` (`analysis/slices.py`).

### Intervals

- **Bootstrap interval:** a 95% percentile bootstrap, 2,000 replicates, bootstrap seed 3. Within each type, whole
  merged groups are drawn from the union of groups with a row in G test or any L test (val and `test_heldout`
  from their own groups). One draw is shared by both arms and every seed. Types are drawn independently of each
  other.
  - **Exposure contrast** (confirmatory and descriptive): groups only, with the three seeds held fixed.
  - **Inflation and the other L − G deltas:** seeds are also resampled, independently per arm, with the same seed
    draw for every type.
- **t interval:** on the seed-level values. For the contrast that is a one-sample t on the per-seed pooled
  contrasts; for the inflation, a Welch interval on the per-seed macro AUCs of the two arms (unpaired: an L run and
  a G run with the same seed number are different trainings on different splits, not a pair).
- Both intervals decide. If they give different outcomes under the rule, the reading is "unresolved". For the
  inflation the Welch interval is co-deciding, not only a check: in the review's null simulations (see the
  amendment and Limits) the bootstrap interval under-covered when seed variance dominated and the Welch interval
  when sampling variance did, and the two excluded 0 together in 2–7% of replications.
- 2,000 replicates, because with 200 the percentile endpoints under-cover (93% in the review's simulations); 400
  and above were nominal.

### Amendment, 2026-11-23 (before any run)

Made in review of the PR that adds this page. When it was made, no leaky split, no Stage 0 figure and no L model
existed; nothing had been submitted to klone.

1. **The contrast's bootstrap holds the seeds fixed.** The plan resampled seeds on top of groups for every
   estimate. Each row carries its three seeds' split and exposure with it, so drawing groups already resamples the
   scatter's randomisation; drawing seeds as well counts it twice. In the review's null simulations (1,500
   replications at 400 or more replicates, with and without per-model quality differences, no memorisation) that
   form covered 0 in 98–100% of replications, against 95.7% for groups only, and its interval was about 1.5 times
   as wide. The implementer's simulations agreed (99.7% against 95.3%).
   Exposure is randomised inside each model, so under the null a better or worse model shifts its exposed and
   unexposed rows alike and adds no seed-level variance to the contrast. The inflation keeps its seed resampling,
   since seed-to-seed quality differences are real variance there (with per-model quality differences, the
   groups-only form covered the inflation in only 19–37%).
2. **Seeds are counted from the data.** A seed whose strata are all blank contributes no per-seed contrast, and
   with fewer than two the t interval does not exist. A label is confirmatory only with three estimable seeds (for
   the inflation, the smaller of the two arms' counts) and its t interval; otherwise it ends in
   "(provisional: k of 3 seeds)", or "(provisional: no t interval)" when the seeds are there but the interval is
   not. A t interval that exists still decides disagreement at two seeds; provisional is added to "unresolved",
   not put in its place.

## Pre-registered rule (committed before any L model exists)

The labels in quotes are the exact strings `rule_outcome()` prints.

- "leak shown" if the pooled contrast's upper bound on (exposed − unexposed) error is below 0, with three
  estimable seeds.
- "exposure hurts" if its lower bound is above 0. This is reported as its own outcome, not as a leak.
- "not shown" otherwise, reported with the interval.
- **Inflation** (pooled; per type is descriptive): "shown" if the interval lies above 0; "no material inflation" if
  it lies inside ±0.006 AUC; otherwise "unresolved, upper bound X".
- Against the stored baselines, the inflation labels carry
  "(descriptive: runs from different dates and environments)". They are confirmatory only with a fresh G arm.
- The 0.006 margin is round 3's own single-seed caveat ([`retrain-2026-10.md`](retrain-2026-10.md), "What this does
  not establish": two runs of one setting differed by 0.006 in best validation macro-F1).
- A label is provisional, whatever its direction, with fewer than three estimable seeds or no t interval (see
  the amendment): it ends in "(provisional: k of 3 seeds)" or "(provisional: no t interval)", added after
  "unresolved (the bootstrap and t intervals disagree)" when the two intervals disagree. A run stopped after
  Stage 1 reads "(provisional: 1 of 3 seeds)". No stopping rule uses Stage 1's numbers.
- If every stratum is blank, the contrast reads "not estimable"; that is not an outcome of the rule, and it is
  marked provisional.
- The constants live in `analysis/split_leak.py`, and a test checks that this page quotes them.

## Stages (J1–J3 decided 2026-11-26)

| Stage | Needs | Does |
|---|---|---|
| 0 | klone CPU, minutes | `make-split`, `check`, `bound` |
| 1 | about 30 GPU-h | L arm, five types, seed 42 |
| 2 | about 60 GPU-h | L arm, seeds 43 and 44 |
| optional | about 95 GPU-h | fresh G arm, three seeds, interleaved with L in the same array (`FRESH_G=1`) |

**Stage 0 `bound`** uses the stored seed-42 predictions and the exposure census. It writes three figures into this
page before Stage 1:

- A **memorisation bound** on the inflation. The multi-member rows of the grouped model's test set are scored as if
  scattered and memorised: each direct companion is in train with probability 0.7, and an exposed row gets a
  perfect score (or, in a second column, its train companions' class). The AUC is then recomputed. It is not a
  strict bound, because it leaves out the effect of selecting the checkpoint on a leaky val.
- The expected inflation interval half-width at three seeds, and so whether the ±0.006 band can be reached. If not,
  this page says in advance that a null will read "unresolved".
- The minimum detectable error-rate difference for the confirmatory contrast at three seeds (power 0.8; it ignores
  clustering, so it is optimistic).

### Decisions (Jon, 2026-11-26)

- **J1, scope.** Stages 1 and 2: the L arm at three seeds (42, then 43 and 44), five types, about 90 GPU-h. No fresh
  G arm (`FRESH_G=0`), so the inflation against the grouped models compares with round 3's stored runs and reads
  "descriptive: runs from different dates and environments", as the rule already says.
- **J2, launch.** Go now, `MAX_PARALLEL=4` on `ckpt-all`. Checkpoints are written under `/gscratch/scrubbed` (`$RUNS`)
  and deleted after scoring; the small outputs (`$RUNS/report/`, predictions, training records, logs) are copied to
  `/gscratch/makelab/$USER/split-leak-2026-11/` when the report job ends, so the 21-day scrubbed purge cannot take them.
- **J3, run despite power.** Stage 0 says the ±0.006 band cannot be reached at three seeds (below). Jon chose to run
  anyway because the memorisation bound, +0.0227 pooled, is well above 0.006: a leak of that size is detectable. The
  consequence is fixed here in advance: **a null reads "unresolved", not "no material inflation"**, and the
  confirmatory contrast can see only error-rate differences of about 0.027 pooled (MDD below) or larger.

### Stage 0 figures

Run 2026-11-26 on klone: job `43570213` (CPU, 5 min, exit 0), commit `ee2f046`, clean tree; written to
`$RUNS/report/bound.md`. `design.json` sha256 `2c6202de20fe4de9bca6346b71f59d751c437f36d4240b0eced3c71080a90d0a`,
`bound.json` sha256 `897bff44eb56cd8914d0d3c5297fee157f16c0034840f32282ed1083ad01410b`. The exposure census passed for
every type and seed (observed against iid expectation, 0.95 to 1.03). The rawLabels cache read is round 3's 54-file
cache; it matches the pin in [`depth-ablation-2026-11.md`](depth-ablation-2026-11.md) (`42c0dcfa…`) only when the
file list is sorted bytewise (`LC_ALL=C`), which is how `shasum *.csv` orders it on macOS. Under klone's default
`en_US.UTF-8` collation the same 54 files hash to `0794af6e…`; the contents are identical.

| Type | grouped test AUC | memorisation bound | companion bound | half-width (3 seeds) | ±0.006 band reachable | MDD |
|---|---:|---:|---:|---:|---|---:|
| CurbRamp | 0.9676 | +0.0100 | -0.0099 | 0.0071 | no | 0.0598 |
| NoCurbRamp | 0.9336 | +0.0318 | -0.0162 | 0.0111 | no | 0.0377 |
| Obstacle | 0.8828 | +0.0358 | +0.0030 | 0.0114 | no | 0.0687 |
| SurfaceProblem | 0.8956 | +0.0285 | -0.0054 | 0.0188 | no | 0.0647 |
| Crosswalk | 0.9799 | +0.0071 | +0.0014 | 0.0158 | no | (blank: under 30 unexposed) |
| pooled (macro) | | +0.0227 | -0.0054 | 0.0060 | no | 0.0274 |

Reading, fixed before Stage 1:

- **The memorisation bound is above 0.006 for every type and pooled** (+0.007 to +0.036; +0.0227 pooled). If round 3
  memorised scattered companions as much as this allows, the inflation would be several times the band.
- **The band is not reachable at three seeds for any type**, and only borderline pooled (half-width 0.0060 against a
  ±0.006 band). So "no material inflation" is out of reach; a result inside the band reads **"unresolved"**.
- **The confirmatory contrast is underpowered for small effects.** At three seeds it detects an exposed − unexposed
  error difference of 0.027 pooled and 0.038 to 0.069 per type, optimistically (clustering ignored). Crosswalk's
  stratum is blank (fewer than 30 unexposed rows).
- The companion column (memorising the train companions' class instead of a perfect score) is near zero or negative,
  so how much a leak inflates AUC depends on whether companions share the label's class.
- `cross_type_test_share` (a test row whose panorama also carries a test row of another type): 2.1% to 5.6%.

## Results

Stage 1 (seed 42) and Stage 2 (seeds 43, 44) ran 2026-11-26 to 11-27 at commit `ee2f046`, clean tree: L-arm arrays
`43571338` (5 runs) and `43571340` (10 runs), report jobs `43571339` and `43571341`, keep jobs `43571342` and
`43571343`, all exit 0. The report reads all three seeds in both arms, so neither label is provisional. Generated
outputs: [`split-leak-2026-11/tables.md`](split-leak-2026-11/tables.md),
[`seeds.md`](split-leak-2026-11/seeds.md), [`slices.md`](split-leak-2026-11/slices.md) and
[`results.json`](split-leak-2026-11/results.json); none names a deployment (checked against the live city list on
2026-11-29, and again on 2026-12-03 for the regenerated `seeds.md`, `slices.md` and `results.json`).

**The inflation is descriptive, not confirmatory (J1).** There is no fresh grouped arm: G is round 3's stored runs,
trained on other dates in another environment. Every L − G number below (inflation, held-out, singleton, gap of
gaps) compares runs that differ in more than the split. Only the exposure contrast, which lives inside the L models,
is a randomised comparison.

### The pre-registered reading

- **Exposure contrast: "not shown"** (95% interval [−0.0209, +0.0209]). Exposed minus unexposed error at 0.5 is
  +0.0007 [−0.0209, +0.0209]; t [−0.0265, +0.0280]; mean true-class probability +0.0026 [−0.0174, +0.0235]; t
  [−0.0252, +0.0301] (`tables.md`). A test row whose panorama or 3 m neighbour sat in the leaky train split was no
  easier for the model than one whose companions did not, within what the interval can see: it does not exclude an
  error difference of about 0.02 either way.
  - **It covers the k = 1 strata only.** Every k = 2 and k = 3+ stratum is blank (fewer than 30 unexposed rows), and
    Crosswalk's k = 1 stratum is estimable for seed 44 only (`tables.md`, strata table). The estimable strata hold
    3,492 of the 7,128 exposed test rows, summed over the three seeds (49%; `results.json`, `strata`). The contrast
    says nothing about rows with two or more direct companions, where memorisation has the most to work with.
- **Inflation: "unresolved, upper bound +0.0094"** (descriptive: runs from different dates and environments).
  Pooled AUC(L on its test) − AUC(G on its test) = +0.0031, bootstrap [−0.0024, +0.0094], Welch
  [−0.0025, +0.0088]. The point estimate lies inside the ±0.006 band, but neither interval does (both reach above
  +0.006), so the rule returns "unresolved" unaided, not "no material inflation". Stage 0's reading (J3) forecast
  that outcome; it did not set it.
  - The +0.0094 is the pooled (macro) bound. Per type, the 95% upper bounds are wider: CurbRamp +0.0076,
    NoCurbRamp +0.0092, Obstacle +0.0204, SurfaceProblem +0.0195, Crosswalk +0.0211 (`tables.md`, bootstrap
    only; per type has no t interval). Per type is descriptive under the rule.

| Type | inflation, test | inflation, val | Δ on the multi-member part × its share of test |
|---|---:|---:|---:|
| CurbRamp | +0.0008 [−0.0055, +0.0076] | −0.0035 | +0.0026 |
| NoCurbRamp | −0.0021 [−0.0124, +0.0092] | +0.0054 | −0.0039 |
| Obstacle | +0.0094 [−0.0015, +0.0204] | +0.0062 | +0.0065 |
| SurfaceProblem | +0.0033 [−0.0128, +0.0195] | +0.0017 | +0.0041 |
| Crosswalk | +0.0042 [−0.0087, +0.0211] | +0.0019 | +0.0033 |
| pooled (macro) | +0.0031 [−0.0024, +0.0094] | +0.0023 | |

Macro-F1 at 0.5 on each arm's own test agrees with the AUC reading: L − G averaged over the three seeds is +0.0028,
−0.0048, +0.0076, −0.0011 and +0.0039 (CurbRamp, NoCurbRamp, Obstacle, SurfaceProblem, Crosswalk), +0.0017 macro
(`results.json`, `secondary`, `macro_f1_test`). Best-epoch val macro-F1, the figure that selects checkpoints, exists
for seed 42 only (the stored G seeds 43 and 44 have no training record): L − G is −0.0069, +0.0097, +0.0118,
+0.0098 and +0.0068, mean +0.0063 (`best_val_macro_f1`). That is one seed, against the 0.006 that two runs of one
setting differed by on this metric (Pre-registered rule), so it shows nothing by itself.

### Reading

- **The leak is small if it exists.** The measured inflation is +0.003 pooled with an upper bound of +0.009
  (descriptive, J1). Stage 0 gave two reference points, and they bracket it:
  - the **oracle memorisation bound** (the Stage 0 table's "memorisation bound"), +0.0227 pooled: every exposed row
    scored perfectly, even when its train companion has the opposite class. No model that memorises its neighbours
    can do this, so it is a ceiling, not an expectation;
  - the **companion bound**, −0.0054 pooled (−0.0162 to +0.0030 per type): every exposed row scored with its train
    companions' class, so a neighbour of the opposite class drags the score the wrong way.

  The observed +0.003 lies between them. That says the L models did not memorise to the oracle ceiling, and did not
  simply copy their companions' class either. It does not say how much memorisation happened: the two bounds
  are Stage 0 scenarios on the grouped model's scores, not models of what training does, and they leave out
  checkpoint selection on a leaky val. No single type's interval excludes zero (Obstacle comes closest,
  +0.009 [−0.002, +0.020]).
- **No sign that generalisation was hurt.** On identical `test_heldout` rows the label-level models score +0.0067
  [−0.0054, +0.0182] against the grouped ones, and on identical singleton test rows +0.0001 [−0.0056, +0.0051].
  The gap of gaps is −0.0036 [−0.0166, +0.0118]. These are pooled AUCs (no within-city AUC was computed), and the
  held-out interval does not exclude a drop of about 0.005 (bootstrap) or 0.012 (t, −0.0117). Most of the +0.0067
  comes from seed 42: by seed number, L − G macro held-out AUC is +0.0199, +0.0018 and −0.0016 for seeds 42, 43
  and 44, because stored G seed 42 has the lowest held-out AUC of the three G runs (0.8615, against 0.8701 and
  0.8794; `results.json`, `heldout_delta.pooled.per_seed_l` and `per_seed_g`). Seeds with the same number are not
  pairs (Intervals).
- **What did matter: the companion's class** (descriptive, not randomised). Against the same unexposed rows, a test
  row with a same-class train companion has 0.039 lower error [−0.060, −0.019], and one whose train companions are
  all of the opposite class has 0.309 higher error [+0.253, +0.366]. Which class a companion has is not randomised
  by the permutation, and rows with an opposite-class neighbour are likely harder or contested to begin with, so
  this is not a causal leak estimate. It is not a like-for-like comparison even descriptively: the comparison rows
  are the whole unexposed pool, not unexposed rows whose own direct companion has the opposite class, so the +0.31
  mixes any leak with how much harder such rows are anyway. It is consistent with Stage 0's companion column, which
  was near zero or negative: memorising a neighbour helps only when the neighbour shares the label.
- **Answer for [#3](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/3):** with round 3's crops,
  labels and recipe, a file-level split inflated test AUC by at most about 0.01 pooled (nominal 95% upper bound),
  and probably less; per type the upper bounds reach about 0.02. The bound is nominal because, with three seeds
  per arm, each interval under-covers in one of the null simulations (Limits); allowing fully for seed variance
  puts the pooled upper bound nearer +0.013 (a reviewer's approximation, not a pre-registered figure). This is
  descriptive, because the grouped arm is round 3's stored runs (J1). The panorama-grouped split stays (it costs
  nothing and closes the mechanism), but the mechanism itself is small under round 3's conditions. This does not
  measure the 2025-08 file split, whose crops, labels and tilt correction differ (Limits).

### Next steps (CPU only, deferred; nothing runs in this PR)

Each would run on klone's CPU from the saved predictions and splits (`/gscratch/makelab/$USER/split-leak-2026-11/`),
with no GPU. All are **post hoc**: chosen after seeing the results, and to be labelled so wherever they are reported.

- A concordance-stratified k = 1 contrast. For a k = 1 row, whether its one direct companion has the same class is
  known whether or not that companion landed in train, so exposed and unexposed rows can be compared within
  same-class and within opposite-class pairs. That turns the companion-class rows above into a randomised
  comparison. Its control should be every non-exposed k = 1 row, or two-label groups only, to avoid the chain-only
  attrition in Limits.
- L − G AUC and error by k (0, 1, 2, 3+), with intervals, to see whether the multi-member deltas (for example
  Obstacle +0.0245, SurfaceProblem +0.0162 in `tables.md`) sit in the k ≥ 2 rows the contrast could not see.
- Within-city AUC for L − G on test and `test_heldout`, since pooled AUC mixes the city–class confound
  ([`retrain-2026-10.md`](retrain-2026-10.md)).
- ~~Regenerating `seeds.md`, `slices.md` and `results.json` with the fixed code.~~ Done 2026-12-02 (Corrections,
  below).

### Corrections after review (2026-11-29)

Made in the Gemini 4 Neon review of this PR. None changes the rule, its outcomes or any number in `tables.md`; the
rule does not read the corrected columns.

- **`slices.md` is one seed per arm.** It uses seed 42 for both arms (`slice_section()` takes the first seed of each),
  and before the regeneration its `test_heldout` L − G headings did not name the seed. Its held-out deltas are a
  seed-42 comparison, not a 3-seed result, and seed 42 is the seed with the largest L − G held-out gap
  (+0.0199 macro, against +0.0018 and −0.0016; see the reading above). Read them as one seed. The code now names
  the seeds in every heading and opens `slices.md` with a line saying it is one seed per arm; the regeneration
  changed only those headings and that line. Averaging slices over seeds is a separate decision for Jon.
- **The Agree threshold in `seeds.md` had no Agree floor.** `secondary()` took the precision-0.92 threshold on
  `p_correct` over all val rows. On a near-separable val that can fall under 0.5, which Agrees labels the model
  calls Disagree. That happened for Crosswalk: all six pre-fix Crosswalk thresholds were 0.000221 to 0.011899
  (`seeds.md` before the 2026-12-02 regeneration), so its pre-fix held-out precisions (0.7901 to 0.8714) described
  that threshold. Every other type's pre-fix threshold was 0.844 or higher, and for those the fixed code gives the
  same threshold and precision (confirmed by the regeneration). Regenerated, the six Crosswalk thresholds are
  0.571818 to 0.834327 and their held-out precisions 0.8824 to 0.9180. The
  fix searches only thresholds ≥ 0.5 (Agree verdicts, the API's tie rule), because calibration gates each verdict
  on its own (`calibration/calibrate.py`, `evaluate_map`). `evaluate.recall_at_precision` itself has no floor; it is
  a per-class ranking figure, not an Agree gate.
- **"held-out coverage" in `seeds.md` was recall.** The old column (`heldout_agree_coverage` in `results.json`)
  was the share of *correct* labels that the threshold Agrees, not a coverage. The field is now
  `heldout_agree_recall`, beside a new `heldout_agree_gate_coverage`: the share of Agree verdicts the threshold lets
  through, analogous to `calibrate.py`'s `gate_coverage` (which is prior-weighted and uses the calibrated
  confidence; this one is unweighted on raw `p_correct`). The recall keeps the old field's values except for
  Crosswalk, whose six values moved with its thresholds from 0.9385–0.9846 to 0.8154–0.9231.
- **The Agree floor is recorded in `results.json`** (added 2026-12-02, from the post-merge review). The floor of 0.5
  was added after the results, so `report` writes it to `results.json` as `post_result_constants.agree_floor`,
  beside the pre-registered `constants` block, which stays as registered.
- **Regenerated 2026-12-02** on klone: CPU job `43734918` (`ckpt-all`, 4 CPUs, 5 min 54 s, exit 0) at master
  `f5c8a78`, clean tree, reading only the durable copy (`--runs /gscratch/makelab/$USER/split-leak-2026-11`,
  `--g-source stored`, seeds 42–44 in both arms). `tables.md` came out byte-identical, so the rule, both labels and
  every estimate are unchanged. `seeds.md`, `slices.md` and `results.json` changed exactly as the four bullets
  above say: the Crosswalk thresholds, precisions and recalls, the recall/gate-coverage columns and fields, the
  seed-naming headings and line in `slices.md`, and `post_result_constants.agree_floor` (0.5). `results.json`'s
  `commit` is now `f5c8a78`; its input sha256s are unchanged. Its sha256 in Provenance is the regenerated file's.
- **Deferred, no effect here:** when both intervals agree on "unresolved", `rule_outcome()` reports the bootstrap
  upper bound, not the larger of the bootstrap and t bounds as it does on disagreement. Here that is +0.0094 against
  a Welch +0.0088, so the label is the same either way. The rule is post-result code and stays as it ran.

## Limits

- The inference is conditional on round 3's grouped split, its crops and its labels. It says nothing about the
  2025-08 file split itself (different crops, labels and tilt correction), which is not reproduced.
- Against the stored grouped runs, the inflation compares runs from different dates and environments; only a fresh
  G arm makes it confirmatory.
- Exposure is randomised only among multi-member rows, so the contrast says nothing about singleton rows (which
  cannot leak).
- With a real effect, the contrast's bootstrap interval (seeds fixed) describes these three trained models, not
  every training run; the seed-level t interval carries that, and "leak shown" needs the two to agree.
- In null simulations the inflation's bootstrap interval covered 0 in 95–99% of replications, but only 81–85% when
  every trained model had its own quality; its Welch interval covered 76–92% under the plain null. Each alone is
  too narrow in one of the two cases, which is why both decide (above).
- The k = 3+ stratum pools rows whose chance of being unexposed differs by an order of magnitude (2.7% at k = 3,
  under 0.1% at k = 6), so inside it exposure is confounded with k. At 30 unexposed rows it will almost always be
  blank.
- Types are resampled independently; a panorama carrying labels of several types links them, which this ignores.
  `check` writes the share of test rows whose panorama also carries a test row of another type
  (`cross_type_test_share` in `design.json`), which sizes this limit.
- The minimum detectable difference ignores clustering within merged groups, so the real one is larger.
- **Control attrition inside k = 1** (added 2026-11-29, from review). `exposure_table()` classes a row as exposed
  when any direct companion is in train, before it looks at the rest of the merged group. A row with no direct
  companion in train but another group member further along the chain in train is chain-only, and drops out of the
  control. So within k = 1, rows in longer chains reach the control less often than the exposed group, while a k = 1
  row in a two-label group can never be chain-only. The unexposed rows therefore lean towards small groups. The
  counts fit this: at k = 1 the exposed share of exposed plus unexposed rows is 0.737 to 0.740 for NoCurbRamp,
  Obstacle and SurfaceProblem over the three seeds, against about 0.7 if no k = 1 row were chain-only (CurbRamp
  0.702, Crosswalk 0.689; `results.json`, `strata`). If group size tracks difficulty, the contrast is biased by an
  amount this study does not measure. Comparing exposed rows with every non-exposed k = 1 row (chain-only
  included), or restricting to two-label groups, would remove it (Next steps).
- The contrast covers k = 1 only (every k = 2 and 3+ stratum is blank), and the across-arm deltas are pooled AUCs
  with no within-city figure.

## Provenance

- Commit of every Stage 0–2 job: `ee2f046`, clean tree.
- `design.json` `2c6202de20fe4de9bca6346b71f59d751c437f36d4240b0eced3c71080a90d0a`, `bound.json`
  `897bff44eb56cd8914d0d3c5297fee157f16c0034840f32282ed1083ad01410b`, `results.json`
  `132ba484bc1ff0c1e093219b538999aae55353a1064a42995524c1a888f67357` (regenerated 2026-12-02 at `f5c8a78`, job
  `43734918`; the Stage 2 original was `d335021375c88dfa3ba323b0382f6f797b97010a0108d6c80e6107e96b0a6899`), all three committed beside this page in
  [`split-leak-2026-11/`](split-leak-2026-11/) (`design.json` and `bound.json` since 2026-12-02, copied byte for
  byte from the durable copy below and checked against the live city list's ids and display names first).
  `results.json` also lists the sha256 of every input it read.
- The 15 L-arm predictions files: sha256 of their sorted per-file `sha256sum` listing
  `2d88d83b6fa0245d76dabfee7d0e7f4f44967499b9e0ca7a1e97c7d9a9b26e8f`.
- Job ids: Stage 0 `43570213`; Stage 1 `43571338` (array), report `43571339`, keep `43571342`; Stage 2 `43571340`
  (array), report `43571341`, keep `43571343`.
- Durable copy of the small outputs (predictions, training records, splits, logs, report):
  `/gscratch/makelab/$USER/split-leak-2026-11/` (175 MB), made by the keep jobs (command under Reproduce). It holds
  everything `report` reads from `$RUNS`, so a regeneration needs nothing from scrubbed. The keep filter skips
  `.txt`, so the two array task lists (`split_leak_tasks_stage1.txt`, `split_leak_tasks_stage2.txt`) were copied in
  by hand on 2026-12-02 (`cp -a -n`, sha256 checked against the originals).

## Reproduce

From the repo root on klone, in the activated environment:

```bash
DATA=/gscratch/makelab/$USER/sidewalk-validator-ai/retrain-2026-10 RUNS=/gscratch/scrubbed/$USER/split-leak
STAGE=0 DATA=$DATA RUNS=$RUNS analysis/split_leak_submit.sh      # CPU: make-split, check, bound -> $RUNS/report
STAGE=1 DATA=$DATA RUNS=$RUNS analysis/split_leak_submit.sh      # L, seed 42 (refuses before Stage 0's outputs)
STAGE=2 DATA=$DATA RUNS=$RUNS analysis/split_leak_submit.sh      # L, seeds 43 and 44
DRY_RUN=1 STAGE=1 DATA=$DATA RUNS=$RUNS analysis/split_leak_submit.sh   # print, submit nothing
```

`MAX_PARALLEL` (default 4) caps the GPU array; `FRESH_G=1` adds the grouped arm. The report job writes
`tables.md`, `seeds.md`, `slices.md` and `results.json` to `$RUNS/report/`; none of them names a deployment.

`split_leak_submit.sh` does not make the durable copy. The keep jobs were submitted by hand from the same directory
as the stages, one per stage, each after that stage's report job (`leak-keep-s1` after `43571339`, `leak-keep-s2`
after `43571341`). As run (from `sacct`, with `$USER` for the netid; `<report job>` is the stage's report job id):

```bash
KEEP=/gscratch/makelab/$USER/split-leak-2026-11
sbatch --parsable --account=makelab --partition=ckpt-all --cpus-per-task=1 --mem=2G --time=1:00:00 \
  --job-name=leak-keep-s1 --dependency=afterany:<report job> --output=logs/%x-%j.out \
  --wrap="mkdir -p $KEEP && rsync -a --prune-empty-dirs --include='*/' --include='*.csv' --include='*.json' \
  --include='*.md' --exclude='checkpoint-*/' --exclude='*' $RUNS/ $KEEP/ && rsync -a logs/ $KEEP/logs/ && du -sh $KEEP"
```

The `--exclude='checkpoint-*/'` in it has no effect: rsync applies the first rule that matches, and `--include='*/'`
comes first, so checkpoint directories are still entered and their `.json` files copied. That is why the keep copy
holds three `checkpoint-217/*.json` files. The command above is recorded as it ran, not corrected.
