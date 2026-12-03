# Does a larger input size help DINOv2-L? (November 2026)

Every validator since 2025-08 trains and serves at 224 × 224 px, while `data_generation.py` stores each crop at a
640 px long side. The backbone study ([`backbone-2026-11.md`](backbone-2026-11.md)) and the context-arm study
([`context-arms-2026-11.md`](context-arms-2026-11.md)) both found no arm that beats the round-3 model, but both held
the input at 224, so neither says anything about resolution. The slices that stay weak are the fine-texture ones:
brick/cobblestone in SurfaceProblem (AUC about 0.63), missing tactile warning in CurbRamp, paint fading in Crosswalk,
stairs in Obstacle. This study retrains the round-3 model with the round-3 recipe at 448 px (518 px as a registered
later arm) against a 224 px rerun in the same environment, at five seeds, and decides with a rule written before
any run (amended once, on 2026-11-27, before any result: see [Amendments](#amendments-2026-11-27-before-any-result)).

Related but a separate axis: [#21](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/21) (the crop
constant, [`crop-constant-2026-11.md`](crop-constant-2026-11.md)) changes **how much of the scene** a crop covers.
This study keeps every crop exactly as it is and changes only **how many pixels of it** the model sees.

## Status

**Main stage run 2026-11-27 to 11-29; decided by the rule: 448 px NO WIN, keep 224 px.** See [Result](#result-2026-11-29).
The text below the result is the registration as it stood before any run, unchanged except for the prose fixes
listed in [Corrections after review](#corrections-after-review-2026-11-29).

**Registration (2026-11-27):** pre-registered, amended before any result. This document, the rule, the power table
([`resolution-2026-11/power.md`](resolution-2026-11/power.md)) and the laptop latency measurement
([`resolution-2026-11/latency_laptop_cpu.json`](resolution-2026-11/latency_laptop_cpu.json)) were committed before
any job was submitted. Nothing has run on klone. What exists:

- `fine_tune_classifier.py --input-res {224,448,518}` (default 224, byte-identical to today) and
  `--gradient-checkpointing` (a memory fallback, off by default).
- [`backbones.py`](../backbones.py): `input_sizes`, `tokens_at`, and an `input_res` argument to
  `preprocess_spec`, `preprocess_sha256`, `build_image_processor` and `backbone_settings`.
- `publish_to_hf.py`: `check_backbone` refuses a run whose `input_res` is not 224, or whose best checkpoint's saved
  `preprocessor_config.json` does not resize and crop at 224 (serving reads 224 today).
- [`analysis/resolution_study.py`](../analysis/resolution_study.py) (`power`, `bench`, `report`), the klone pair
  [`analysis/resolution_submit.sh`](../analysis/resolution_submit.sh) and
  [`analysis/resolution.slurm`](../analysis/resolution.slurm), and the pins in
  [`analysis/resolution_inputs.json`](../analysis/resolution_inputs.json).
- Tests: `tests/test_input_resolution.py`, `tests/test_resolution_study.py`, `tests/test_resolution_slurm.py`.

## Result (2026-11-29)

All 50 main-stage runs (5 types × {224, 448} × seeds 42–46, klone array 43577377) finished and every one passed
`consistency`, so all count. Report: klone job 43613558 at `9daf84d`, outputs in
[`resolution-2026-11/`](resolution-2026-11/) ([`decision.md`](resolution-2026-11/decision.md),
[`runs.md`](resolution-2026-11/runs.md), [`slices.md`](resolution-2026-11/slices.md),
[`cost.md`](resolution-2026-11/cost.md), [`gate.md`](resolution-2026-11/gate.md), [`env.md`](resolution-2026-11/env.md)).
`gate.md` and `provenance.json` were regenerated on 2026-12-02 at master `f5c8a78` (klone CPU job 43734924, 11 min 28 s;
[Corrections](#corrections-after-review-2026-11-29)); the other six outputs came out byte-identical.

**448 px: NO WIN (0 of 3 target types win; 2 needed). Keep 224 px.**

| type | role | D within-city held-out [95%] | seeds above the 224 mean | Δ test AUC [95%] | verdict |
|---|---|---|---|---|---|
| Obstacle | target | +0.008 [−0.013, +0.030] | 3 of 5 | +0.004 [−0.002, +0.010] | NO GAIN |
| SurfaceProblem | target | −0.036 [−0.072, +0.000] | 1 of 5 | +0.007 [+0.000, +0.013] | NO GAIN |
| NoCurbRamp | target | −0.004 [−0.021, +0.013] | 3 of 5 | +0.002 [−0.003, +0.006] | NO GAIN |
| CurbRamp | guard | +0.037 [+0.009, +0.065] | 5 of 5 | +0.002 [−0.003, +0.008] | pass |
| Crosswalk | texture guard | −0.001 [−0.016, +0.015] | 3 of 5 | +0.001 [−0.008, +0.009] | descriptive |

No texture slice falls at 99%, and all six slice × split checks were evaluable.

Reading (descriptive, not part of the rule):

- **The texture hypothesis did not hold.** The slices it was built on did not improve: brick/cobblestone held-out
  D = −0.080 [99%: −0.179, +0.019], and SurfaceProblem as a whole leans the wrong way on held-out (1 of 5 seeds
  above the 224 mean), while its in-distribution test AUC rose slightly (+0.007). That pattern, better on the
  training cities and worse on new ones, is consistent with a larger input fitting city-specific texture, though
  this study cannot tell that apart from noise.
- **CurbRamp, the guard, gained**: +0.037 within-city held-out, all five seeds above the 224 mean, interval clear of
  zero. It is not a target and the rule does not act on it. On a WIN it would have been adopted with the rest; on
  NO WIN it is a lead, not a decision. Its missing-tactile-warning slice leans the same way (held-out +0.026,
  99% interval crossing zero).
- **Cost.** 448 trains at about 4× the 224 step time on the same GPU (Obstacle on A40: 6.0 vs 1.4 s/step) and
  serves at 3.4× on an A40 at batch 1, the API's pattern (84.0 vs 24.9 ms per crop; 1.20 vs 0.35 classifier hours
  per night at the 800-label cap across 64 cities; [`cost.md`](resolution-2026-11/cost.md)). An earlier version of
  this line quoted batch 16 (66.7 vs 17.7 ms, 3.8×); that figure is in
  [`bench_nvidia_a40.json`](resolution-2026-11/bench_nvidia_a40.json), the bench job's output, committed on
  2026-12-02 byte for byte (it matches its `provenance.json` pin).
- **Power caveat.** As registered, five seeds detect only large effects (+0.05 on every target: 0.86; +0.03: 0.39),
  so this null means "no large gain at 448", not "no gain".
- **Environment.** The in-env 224 rerun tracks round 3 within about ±0.01 on test; on held-out two of the 15
  seed × type rows differ by more than 0.02 (Obstacle seed 44: −0.024; NoCurbRamp seed 42: +0.025), within the
  seed spread the rule's interval carries ([`env.md`](resolution-2026-11/env.md), seeds 42–44).

**J3 (the 518 arm): not run, decided by Jon on 2026-11-29.** 518 costs 245–423 GPU-hours. It would test only the
position-table argument (point 3 of [Why now](#why-now)) on top of a 448 arm that showed no gain on any target, so
the chance it wins is low. The open lead is CurbRamp alone at 448. Its five 448 runs already exist, so more runs would
not settle it: it was a guard, not a hypothesis, and these held-out deployments have been read by five studies
(threat 5), so confirming it needs a fresh held-out set (round 4). Whether to pursue it is Jon's call.

### Reading after review (2026-11-29)

Added after the second-opinion review on [PR #133](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/133).
Descriptive, not part of the rule; the outcome above does not change. Every figure is from a committed file, named
in each bullet.

- **SurfaceProblem came within 0.0004 of REGRESSION.** D = −0.036 [−0.0716, +0.0004]; a target is a regression when
  the upper end is below zero (`decision.json`).
- **The drop is in one deployment.** On held-out, 448 lost on private city A (outside the US: 0.656 → 0.580,
  −0.076) and gained on both US deployments (private city B +0.020, tucson-az +0.018; `runs.md`). It also gained on
  in-distribution test (pooled test AUC +0.007 [+0.0003, +0.0127], all five seeds; `decision.json`). The
  brick/cobblestone slice on held-out fell −0.080 at 95% [−0.151, −0.009], 0 of 5 seeds above the 224 mean
  (`slices.md`); the rule's 99% texture screen, [−0.179, +0.019], did not trip (`decision.json`).
- **One deployment carries most of each type's weight.** The endpoint weights each held-out deployment by
  n_correct × n_incorrect. On the round-3 held-out rows (`docs/retrain-2026-10/per_city.csv`, the same split and
  row counts as this study) the largest deployment's share is: NoCurbRamp 98.8% (private city B), CurbRamp 76.3%
  (private city A), Crosswalk 72.9% (private city B), SurfaceProblem 57.6% (private city A), Obstacle 50.2%
  (private city B; private city A 44.8%). Weighted equally over the three deployments (from `runs.md`'s rounded
  per-deployment Δ), SurfaceProblem reads −0.013 and CurbRamp +0.021.
- **CurbRamp's gain shows at the gate as volume, not as coverage.** On its 546 held-out rows, 448 passed 177 Agree
  verdicts through the 0.92 gate against 224's 167 (+6%, seed means), at the same precision, 0.996 (`gate.md`).
  Coverage barely moved (0.714 → 0.712) because it is the prior-weighted share of *each arm's own* Agree verdicts
  that pass 0.92 (`calibrate.evaluate_map`), and 448 gave more Agree verdicts in total: a flat share of more Agree
  verdicts means more gated votes. `gate.md` has no per-arm Agree totals, so that follows from the arithmetic,
  167 / 0.714 ≈ 234 against 177 / 0.712 ≈ 249 (approximate, since coverage is prior-weighted and gated n a count). 448 also passed held-out Disagree verdicts in only
  one of its five seeds (`gate.md`'s gated n of 12 is the five-seed mean, so all of them come from that seed), at
  0.660 precision in that seed, below the 0.92 the gate is fitted to; 224 passed none
  ([Corrections](#corrections-after-review-2026-11-29)). Most of the +0.037 AUC comes from private
  city A (+0.044 on 76.3% of the weight; `runs.md`).
- **Against the +0.015 bar.** The 95% upper ends fall below it on SurfaceProblem (+0.0004) and NoCurbRamp (+0.013),
  not on Obstacle (+0.030; `decision.json`). For those two types the data argue against even a bar-sized gain, not
  only a large one.

**Methods notes** (the registered rule is unchanged):

- *Seeds are paired, the interval treats them as unpaired.* Both arms use seeds 42–46, so arm and baseline share the
  head's initialisation and the data order. The registered interval adds the two arms' seed variances, which ignores
  that pairing and is conservative. Using the same-seed differences instead (`decision.json`, `arm_values` minus
  `base_values`), the seed term of D's standard error is 0.0098 instead of 0.0130 on SurfaceProblem and 0.0030
  instead of 0.0107 on CurbRamp. With that term, SurfaceProblem's interval would end at about −0.005, wholly below
  zero. All five same-seed differences are negative (−0.072 to −0.014, `runs.md`). The arm reads NO WIN either way,
  because no target type reaches the bar. A future rule should pre-register a paired seed term, or draw independent
  seeds per arm.
- *The floors are a harm screen, not non-inferiority.* A3 calls them "interval non-inferiority", but a floor check
  fails only when the interval lies wholly below −0.005 (`hi < floor`), so it catches clear harm. Classical
  non-inferiority would need the interval's lower end above −0.005 (`lo > floor`). Here every floor also meets the
  stricter reading: the lower ends are Obstacle −0.0021, SurfaceProblem +0.0003 and NoCurbRamp −0.0029 on test AUC,
  and CurbRamp −0.0027 on test AUC and +0.0090 on held-out (`decision.json`).
- *The interval covers these three deployments, not deployments in general.* The bootstrap resamples panoramas
  within the three fixed held-out deployments, so a result says how the arm does there. With one deployment carrying
  most of a type's weight (above), it says little about a new city.
- *The bootstrap term's degrees of freedom are taken as infinite* (A2). That suits the type-level endpoint (hundreds
  of panoramas) but is optimistic on small slices. Three of the six texture checks that enter the rule have 66–78
  evaluation rows (paint fading on test and held-out, brick/cobblestone on test; `slices.md`), so their 99% intervals
  are somewhat too narrow. No verdict depends on it: none of the six falls, and a wider interval would make a fall
  less likely, not more.

### Next steps

- **SurfaceProblem error analysis (deferred).** A CPU-only look at the errors 448 makes against 224 on private city A
  and on brick/cobblestone. It needs the per-run predictions, which are on klone (`$KEEP`), not in the repo.
- **CurbRamp at 448, on round 4's fresh held-out deployments only.** Put gated volume at fixed precision in the bar
  beside within-city AUC: the number of Agree votes passing 0.92 at a precision no lower than 224's, not coverage
  alone, whose denominator moves with the arm. Report the Disagree votes the gate passes with their precision too:
  here 448 passed held-out Disagree votes in one seed of five (five-seed mean 12) at 0.660 precision in that
  seed, where 224 passed none. Note the 3.4×
  serving cost at batch 1.
- **Future studies** report the equal-weighted deployment mean beside the n_correct × n_incorrect weighted one, so
  a single dominant deployment is visible in the headline table.

### Corrections after review (2026-11-29)

Prose fixed in place, each checked against the committed outputs:

- The cost bullet quoted A40 latency at batch 16 (66.7 vs 17.7 ms, 3.8×) from `bench_nvidia_a40.json`, which was not
  committed then (it is now, below). It now cites the committed batch-1 A40 figures in `cost.md` (84.0 vs 24.9 ms, 3.4×; 1.20 vs 0.35 h per
  night).
- The environment bullet said "one seed differs more" and listed two. It now says two.
- The report section and threat 8 said `env.md` compares at seed 42 only. `env.md` has seeds 42–44 for all five
  types. Of those reference files, `analysis/resolution_inputs.json` pins seeds 43 and 44 only for CurbRamp and
  SurfaceProblem. The Crosswalk, NoCurbRamp and Obstacle files for seeds 43 and 44 were read unpinned; their hashes
  are recorded in `provenance.json`. `env.md` is not a gate.
- Job IDs: smoke 43577190 and bench 43577191, both at `9daf84d`, from the kept ledger (`resolution_jobs.txt` in the
  `$KEEP` copy on klone, read 2026-12-02). The ledger has no `resume` row: all 50 tasks completed under array
  43577377, the longest in 8 h 03 min against the 9 h 05 min limit. The main array (43577377) and the report job
  (43613558) are above. (An earlier version of this bullet said the smoke and bench IDs were recorded nowhere, and
  implied that `resume` jobs had run.)

Code fixed after the run. None of these changes the outcome:

- `gate_markdown` averages coverage and gated n over every seed, but precision only over the seeds that gated at
  least one label, while the `seeds` column showed the full count. A precision cell resting on fewer seeds now reads
  e.g. `0.660 (2 of 5 seeds)`. The committed `gate.md` predates this fix. Its hash is pinned in `provenance.json`, and
  it keeps only seed means, so which rows are affected cannot be read from the repo. The candidates are the Disagree
  rows with a small gated n, such as CurbRamp 448 on held-out (gated n 12, precision 0.660). Regenerated on 2026-12-02
  (`report` on the `$KEEP` copy at master `f5c8a78`, klone CPU job 43734924): four precision cells changed, all
  Disagree rows, and no other cell. Crosswalk 224 on `test` (1.000) and on `test_heldout` (0.800) each rest on 4 of 5
  seeds; CurbRamp 448 on `test` (0.954) and on `test_heldout` (0.660) each rest on 1 of 5 seeds. So the held-out
  0.660 is one seed's precision, not a five-seed mean (the reading and next-step bullets above now say so).
  `provenance.json` changed too (next bullet).
- `provenance.json` now records `epochs`, `min_boot`, `allow_gc` and `allow_batch`. The committed file predates this
  and lacks the four keys. Its output hashes stay valid, and `decision.json` (`rule.min_boot` 200) and `cost.md`
  (full step counts, no gradient checkpointing) show that the registered defaults were used. On regeneration
  `provenance.json` gains these keys and a new `report_git`; `gate.md` and its hash change too if a precision cell
  does (above). No other output changes. Confirmed on 2026-12-02: the four keys are `epochs` 25, `min_boot` 200,
  `allow_gc` false and `allow_batch` false; `report_git`'s commit moved from `9daf84d` to `f5c8a78`; the `gate.md`
  hash changed; every input hash in `files_read` is unchanged, and the other six output hashes are unchanged.
- `consistency` and the job's pre-scoring check now test the saved processor's shortest-edge resize
  (`backbones.input_sizes`: 256 / 512 / 592), not only its crop. The 50 committed runs pass. `provenance.json` pins
  one processor hash per size, and both hashes rebuild from repo files: the hub's processor at 224, and
  `preprocess_spec` at 448 (`tests/test_resolution_study.py`).
- `publish_to_hf.check_backbone` now also refuses a best checkpoint whose saved processor does not resize to 256 and
  crop to 224 × 224, so a 448 model with no `training_run.json` cannot be published. The five published model repos'
  processor files pass.
- Deferred: a slice below 30 rows or 8 of a class leaves `n` blank in `slices.md`, which the table's header states.
  Filling it in would change the committed `slices.md`, whose hash is pinned.

Review 1 of the readout (2026-12-02), on [PR #133](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/133).
No committed output was regenerated or edited, and the outcome does not change:

- The CurbRamp reading bullet said its gain "did not reach the gate", from held-out Agree coverage alone (0.714 →
  0.712). Coverage is a share of each arm's own Agree verdicts; on the same 546 held-out rows the gated count rose
  from 167 to 177 at 0.996 precision (`gate.md`). That bullet and the CurbRamp next step now quote gated volume at
  fixed precision, and the held-out Disagree votes 448 passes (about 12 per seed at 0.660 precision; 224 passes
  none). The 2026-12-02 regeneration showed those votes all come from one seed of five; the bullets above now say so. Obstacle (coverage +0.028, gated n +1) and SurfaceProblem (+0.051, +3) show the same mismatch on held-out.
- The note on the bootstrap's degrees of freedom said "slices of 30 to 80 rows". It now names the three texture
  checks with 66–78 rows and says no verdict depends on them.
- The two "on regeneration" sentences above now name `report_git`, `gate.md` and `gate.md`'s hash too.
- J5 (latency threshold) is marked moot under NO WIN.
- `publish_to_hf.check_backbone` refuses a processor file it cannot read (integer `crop_size` or `size`, as older
  processors saved them, or a file that is not a JSON object) with `PublishError`, not an `AttributeError`. New tests
  cover that, a 448 × 224 crop, the job's crop check on its own (right resize, wrong crop), and `allow_gc` /
  `allow_batch` recorded under their own keys.

Review 2 of the readout (2026-12-02), with the reviewer's klone checks, which confirmed the committed outputs. Again
nothing pinned was regenerated or edited:

- [`bench_nvidia_a40.json`](resolution-2026-11/bench_nvidia_a40.json) is committed byte for byte from `$KEEP`. Its
  sha256 (`216afea8…`) equals the `runs-dir/bench_nvidia_a40.json` pin in `provenance.json`. It is a report input,
  not one of the hashed `outputs`, so no pinned output hash moves. Its rows give the batch-1 (84.0 vs 24.9 ms) and
  batch-16 (66.7 vs 17.7 ms) figures above.
- The job IDs bullet now gives the smoke (43577190) and bench (43577191) IDs, and says the kept ledger has no
  `resume` row.
- The CurbRamp gate bullet said "a flat share with more gated verdicts means more gated votes", which is circular.
  It now says that a flat share of more Agree verdicts means more gated votes, and that the larger Agree total
  follows from the arithmetic, since `gate.md` prints no per-arm totals.
- `check_backbone` gives "unreadable layout" for falsy non-objects too (`[]`, `""`, `0`, `false`), while a missing
  file or a `None` field still fails the size check. Its message prints only `crop_size` and `size`.

## Amendments (2026-11-27, before any result)

The rule was registered at `f7ec515` and amended once, on 2026-11-27, after the design review on
[PR #133](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/133#issuecomment-7219788790) and before any job was submitted (nothing has run on klone, so no number could have
informed a change). Jon decided J1 (five seeds) that day and delegated the statistical design to standard practice.
Each change below cites the review item it answers.

| | registered at `f7ec515` | amended 2026-11-27 | review item |
|---|---|---|---|
| A1. seeds | 3 (42–44) | **5** (42–46); the launcher's default, the cap and `DECISION_RULE["seeds"]` moved with it | J1 (Jon) |
| A2. interval | Welch t, degrees of freedom from the two seed terms only (one-sided error 0.2–1% at a nominal 2.5%) | t with **Satterthwaite degrees of freedom over all three terms** (both seed variances and the bootstrap term, whose own degrees of freedom are taken as infinite); calibrated at 2.4–2.6% in simulation. `context_arms.seed_mean_delta(..., df="all_terms")`; its default, which the decided context-arms study used, is unchanged and tested | B1.1 |
| A3. guard and test floors | point estimates: CurbRamp's D ≥ −0.005 and its test Δ ≥ −0.005; each target's test Δ ≥ −0.005 | **interval non-inferiority**: a check fails only when its 95% interval lies wholly below −0.005. The test AUC Δ is now the seed-mean pooled test AUC Δ with the same interval (a point veto fired 22–35% of the time under no change on CurbRamp) | B1.2 |
| A4. texture screen | the 95% interval wholly below zero | the **99%** interval wholly below zero, so six slice × split checks give about 3% chance vetoes in all, not up to 14% | J6 note |
| A5. power | criteria 1–2 only, labelled upper bounds | the **full rule** simulated (targets, guard, test floors, texture screen) at 3 and 5 seeds | B1.3 |
| A6. bootstrap floor | an interval built with however many resamples survived | fewer than **200** kept resamples (`min_boot`) withholds the interval: the target reads INCOMPLETE, a slice *not evaluable* | S1 |
| A7. the scoring processor | checked in the job after `evaluate.py` had scored | checked **before** `evaluate.py`; the processor is copied to `$KEEP` and `consistency` requires it to crop the run's size | S2 |
| A8. `input_res` record | `args.input_res` | the model input actually used (`backbones.input_sizes`), so a DINOv3 row records 256 | S3 |
| A9. gradient checkpointing | recorded only | in the **run key** (no attempt mixes the two) and counted only with `report --allow-gc` | S4 |
| A10. smoke memory | printed | the smoke job **fails** unless every run used SDPA attention and peaked under 36 GB (`MEM_CEILING_GB`) | S5 |
| A11. requeue after training | re-ran the Trainer from the final checkpoint, rewriting `training_run.json` | a `trained` marker: a requeued element that had finished training only scores | S6 |
| A12. cap | 56 | **92** | J2 |

Also from the review's nits: each slice's bootstrap takes its own seed (`slices.slice_seed`); Crosswalk's proposal on
a WIN uses the same interval test as every other type; the smoke job fails clearly when `cities.json` is missing;
threat 9 and the processor note below.

## Why now

1. **The crops hold more detail than the model sees.** The crop's native detail is `2 × crop_half_px` in the
   2048 px view, a median of about 470–510 px per type. At 224 px about 90% of crops are downsampled. Only 6–12%
   per type are under 256 px natively, so most of them have detail to give at 448.
2. **The weak slices are texture.** Brick/cobblestone, worn paint and tactile domes are spatial-frequency cues that
   a 2× downsample removes first.
3. **DINOv2 was pretrained for it.** `facebook/dinov2-large`'s position table is a 37 × 37 grid (518 px at patch
   14); 224 px interpolates it *down* to 16 × 16. At 518 the table is used as pretrained, and 448 needs a smaller
   interpolation (37 → 32) than 224 does.
4. **It is the cheapest unanswered axis.** It needs no new data, no new backbone and no new architecture, only a
   flag.

## What changes, and what is held fixed

The **only** difference between an arm and the baseline is the input size, applied identically everywhere a crop
becomes a tensor:

| path | 224 (today) | 448 | 518 |
|---|---|---|---|
| train augmentation | `RandomResizedCrop(224, scale 0.7–1.0)` + flip | `RandomResizedCrop(448, …)` + flip | `RandomResizedCrop(518, …)` + flip |
| val / test / held-out | shortest edge 256, centre-crop 224 | shortest edge 512, centre-crop 448 | shortest edge 592, centre-crop 518 |
| saved processor (evaluate.py, export_onnx.py, serving) | as above | as above | as above |
| tokens per image | 256 | 1,024 | 1,369 |
| position table | bicubic 37 → 16 | bicubic 37 → 32 | as pretrained |

- **The field of view is unchanged.** The resize scales with the crop (`res × 256 / 224`), so the centre crop
  keeps the same 87.5% of the stored crop at every size (`backbones.input_sizes`; tested).
- **Evaluation needs no new flag.** `evaluate.py` and `export_onnx.py` build their processor from the checkpoint's
  saved `preprocessor_config.json`, so the predict path that scores `test_heldout` uses the run's size by
  construction. Before `evaluate.py` scores a run, `run_one` checks that the best checkpoint's saved processor crops
  the run's size and copies it to `$KEEP`, where the report checks it again (A7).
- **The 224 processor files differ in keys, not output.** At 224 the default path builds the processor from the hub
  config, while a 448 or 518 run builds it from `preprocess_spec`, so the two arms' `preprocessor_config.json`
  files carry different keys (and hashes) for the same transform. The output at 224 is identical (tested).
- **Position embeddings.** HF's `Dinov2Embeddings.interpolate_pos_encoding` runs on every forward pass: bicubic to
  `(H / 14, W / 14)`, the CLS position untouched, and the table returned unchanged when the grid already matches
  (518). `tests/test_input_resolution.py` checks this on a tiny DINOv2 config at 224, 448 and 518, including the
  gradient under checkpointing.
- **Held fixed (the round-3 recipe):** `facebook/dinov2-large` at its pinned revision, the round-3 split
  (`analysis/resolution_inputs.json` pins every `split.csv`), lr 1e-5, 25 epochs, per-device batch 8 × gradient
  accumulation 4 (effective batch 32, as round 3), hard targets, best checkpoint by val macro F1, the loss divided by
  the accumulation steps (`model_accepts_loss_kwargs = False`), fp32, and the backbone study's env (torch 2.7.1,
  transformers 4.56.2, pandas 2.3.1). The 224 arm is a **rerun in this env**, not round 3's own runs.
- **Refused combinations.** `--input-res` other than 224 needs `--output-dir` and is refused with `--backbone`,
  `--context-arm`, `--region-conditioning` or `--init-from`, so no run can mix two experiments. It enters the run
  key (`input_res`), so a resume across sizes is impossible. The default adds nothing to the key, so every existing
  run key and output is unchanged (tested).
- **Provenance.** `training_run.json` records `input_res` (the model input actually used, A8),
  `gradient_checkpointing` (also in the run key when set, A9), `attn_implementation` and the `backbone` block's
  preprocessing and its hash at the run's size.

## Arms

| arm | tags | seeds | role |
|---|---|---|---|
| 224 px rerun | `res-r224`, `res-r224-s43` … `res-r224-s46` | 42–46 | baseline |
| 448 px | `res-r448`, `res-r448-s43` … `res-r448-s46` | 42–46 | the arm under test |
| 518 px | `res-r518`, … | 42–46 | **registered later arm**: submitted only on Jon's word (J3), judged by the same rule |

## Types

| type | role | train / val / test / held-out rows | why |
|---|---|---|---|
| Obstacle | target | 10,554 / 2,262 / 2,266 / 1,812 | stairs, small objects |
| SurfaceProblem | target | 10,500 / 2,250 / 2,255 / 847 | brick/cobblestone, cracks |
| NoCurbRamp | target | 12,199 / 2,607 / 2,613 / 743 | ramp edge versus curb at distance |
| CurbRamp | guard | 6,925 / 1,487 / 1,479 / 546 | the best model; must not get worse; holds missing tactile warning |
| Crosswalk | texture guard | 2,089 / 448 / 445 / 138 | in the study only for its paint-fading slice (J4) |

Each type has three held-out deployments. Private ones are lettered in every table (`private city A (US)`), never
named.

## Memory and time

**Memory.** At 224 px, DINOv2-L at batch 8 peaked at 8.0 GB in the backbone study. The context study's
`view_heatmap-r448` (a 224 pass plus a 448 pass, batch 8) peaked at 20.2 GB, so one 448 pass is about 17–18 GB and
518 about 21 GB (attention is SDPA). Both fit a 48 GB L40S (and the A40/L40 nodes of the constraint) at batch 8, so
the plan keeps batch 8 × accumulation 4 and **does not** use gradient checkpointing. The smoke job prints each size's
measured peak and **fails** unless every run used SDPA attention (eager attention would add about 26 GB at 448) and
peaked under 36 GB, so a 40 GB A100 of the constraint fits too (A10). If one does not fit, the fallbacks are, in
order, `GC=1` (`--gradient-checkpointing`, same maths, slower) and then `BATCH=4` (per-device 4 × accumulation 8, the
same effective batch); both are recorded in `training_run.json`, both are in the run key, and both count as
deviations: the report counts such a run only with `--allow-gc` or `--allow-batch`.

**Optimizer steps per run** (effective batch 32, 25 epochs): Obstacle about 8,250, NoCurbRamp 9,550,
SurfaceProblem 8,225, CurbRamp 5,425, Crosswalk 1,650; 33,100 per seed for all five types.

**Cost estimate** (from the backbone study's measured 1.21 s/step on CurbRamp and 1.62 s/step on SurfaceProblem
for `dinov2-large` at 224, mean about 1.47 s/step, loading and per-epoch evaluation included, on mixed
A40/L40/L40S). Per layer the work is about `12d² + 2Nd` MACs per token (d = 1024, N tokens), so a step's model work
grows 4.47× at 448 and 6.26× at 518. The lower bound below assumes half of today's step is fixed (data loading,
JPEG/WebP decode, evaluation) and does not grow. The upper bound scales the whole step.

| arm | runs | GPU-hours, lower | GPU-hours, upper | longest single run (NoCurbRamp) |
|---|---|---|---|---|
| 224 rerun | 25 | 68 | 68 | about 3.9 h |
| 448 | 25 | 185 | 303 | 10.6–17.4 h |
| **main stage (224 + 448)** | **50** | **253** | **371** | |
| 518 (later) | 25 | 245 | 423 | 14.1–24.4 h |
| smoke (1 job) + bench (1 job) | 2 | about 2 | about 2 | |

All of it runs on `ckpt` (free, preemptible). At three seeds the figures were 41, 111–182 and 147–254.

**Time limit.** The jobs request 16 h, but the `ckpt-gpu` QOS caps them at `TimeLimit=09:05:00` (context study,
"Time limit"), and a `TIMEOUT` is not requeued. At 448 the three large types run past it, so they need one or two
continuations: `resolution_submit.sh resume` resubmits every started row that has no done marker and is not queued or
running, and the run resumes from its last epoch checkpoint under the same run key. `cost.md` measures the step time
of each run's last attempt.

## Latency against the nightly budget

The nightly AI run scores up to 800 labels per city (`getLabelsToValidateWithAi`,
[`deploy-checklist-2026-10.md`](deploy-checklist-2026-10.md), F6). A larger input changes only the classifier's
share of a request; fetching, cropping and depth do not change.

Measured on the laptop CPU (Apple arm64, 4 threads, torch 2.7.1, fp32, random DINOv2-L weights, batch 1, median of 7;
[`resolution-2026-11/latency_laptop_cpu.json`](resolution-2026-11/latency_laptop_cpu.json)):

| size | tokens | preprocess ms | forward ms | total ms per crop | × 224 |
|---|---|---|---|---|---|
| 224 | 256 | 4.0 | 236.5 | 240.5 | 1.0 |
| 448 | 1,024 | 7.9 | 1,067.6 | 1,075.5 | 4.5 |
| 518 | 1,369 | 11.6 | 1,605.4 | 1,617.0 | 6.7 |

The API serves on makelab2's A40, so the number that matters is the A40's. `resolution_submit.sh bench` measures it
in one 1-hour job pinned to an A40 (`STEP=bench`, batch 1 and 16), and `report --bench` turns it into hours per
night at the cap across the deployments listed. **No latency threshold is pre-registered** (J5): the table is
descriptive, and adopting 448 is the rule's call on accuracy plus Jon's call on cost.

## The pre-registered decision rule

Computed by `analysis/resolution_study.py report` from the runs' records. Constants in `DECISION_RULE`, which a test
checks against this block:

```json
{
  "endpoint": "within-city AUC on test_heldout",
  "statistic": "seed mean of the arm minus seed mean of the in-env 224 rerun",
  "interval": "t_seed_variances_plus_panorama_bootstrap_satterthwaite_all_terms",
  "level": 0.95,
  "min_delta": 0.015,
  "min_target_wins": 2,
  "target_types": [
    "Obstacle",
    "SurfaceProblem",
    "NoCurbRamp"
  ],
  "target_test_auc_floor": -0.005,
  "guard_type": "CurbRamp",
  "guard_floor": -0.005,
  "floors_fail_when": "interval_wholly_below_floor",
  "texture_slices": [
    [
      "SurfaceProblem",
      "tag",
      "brick/cobblestone"
    ],
    [
      "CurbRamp",
      "tag",
      "missing tactile warning"
    ],
    [
      "Crosswalk",
      "tag",
      "paint fading"
    ]
  ],
  "texture_splits": [
    "test",
    "test_heldout"
  ],
  "texture_level": 0.99,
  "texture_fails_when": "interval_wholly_below_zero",
  "seeds": [
    42,
    43,
    44,
    45,
    46
  ],
  "baseline_res": 224,
  "arms": [
    448
  ],
  "later_arms": [
    518
  ],
  "prefer_larger_res_margin": 0.01,
  "within_min_n": 10,
  "slice_min_n": 30,
  "slice_min_class": 8,
  "min_boot": 200,
  "amended": "2026-11-27"
}
```

**The statistic.** For each run, the within-city AUC on `test_heldout` (round 3's definition: per-deployment AUC,
weighted by n_incorrect × n_correct, deployments with at least 10 labels and both classes). D = the arm's seed mean
minus the 224 rerun's seed mean. Its 95% interval is `context_arms.seed_mean_delta(..., df="all_terms")`: the
standard error combines the two seed variances and the bootstrap variance of D, from one joint panorama bootstrap
stratified by deployment that resamples the same rows for every run (`context_arms.within_city_boot`, 1,000
resamples), and the t quantile takes Satterthwaite's degrees of freedom over all three terms, the bootstrap term's
taken as infinite: `ν = (v_a/n + v_b/n + var_boot)² / ((v_a/n)²/(n−1) + (v_b/n)²/(n−1))` (A2). With fewer than 200
kept resamples the interval is withheld and the type reads INCOMPLETE (A6). The pooled test AUC Δ and the slices use
the same interval on their own bootstrap.

**A target type WINS** when all three hold:

1. D ≥ +0.015;
2. the interval's lower end > 0;
3. the seed-mean pooled test AUC Δ is not shown to be worse than −0.005: the check fails only when its interval
   lies wholly below −0.005 (no in-distribution loss bought with a held-out gain; A3).

A target type is a **REGRESSION** when the interval's upper end < 0, and **NO GAIN** otherwise.

**The arm WINS** when all of these hold:

- at least 2 of the 3 target types win;
- **guard (non-inferiority):** neither CurbRamp's within-city held-out D nor its seed-mean pooled test AUC Δ has an
  interval lying wholly below −0.005 (A3);
- **texture (a screen for large harm only):** no texture slice *falls* on `test` or `test_heldout`. A slice falls
  when the seed-mean interval at **99%**, computed on the slice's pooled AUC, lies wholly below zero (A4). A slice
  with fewer than 30 rows, fewer than 8 of either class, or fewer than 200 kept resamples on a split is *not
  evaluable* there, never a failure, and is listed as such (J6).

If the guard or a texture slice fails, or two target wins are out of reach, the arm reads **NO WIN** at once. While a
needed run is missing and a win is still possible, it reads **HELD**.

**On a WIN**, the proposal is to adopt the arm for every type, except a type whose held-out interval lies wholly
below zero or whose test AUC interval lies wholly below −0.005 (that type keeps 224). Crosswalk is judged by the same
interval tests; its type-level numbers stay descriptive. **If 448 and 518 both win**, adopt 448 unless 518's summed D over
the target types exceeds 448's by at least 0.010 (518 costs about 1.5× 448 to serve). **No arm wins:** keep 224, and
the backbone and context nulls stand as resolution-independent at 224 only.

**Descriptive, never decisive:** pooled held-out AUC, per-seed paired deltas, per-deployment AUC, within-city AUC
on `test`, macro F1, recall at precision 0.92/0.95, the 0.92 gate under `majority2` (coverage and precision,
`prior_rules.gate_rows`), Crosswalk's type-level numbers, the stairs slice of Obstacle (35 train / 9 test / 47
held-out rows: too thin to judge), cost and latency.

### Operating characteristics (computed before any run)

From `resolution_study.py power` ([`resolution-2026-11/power.md`](resolution-2026-11/power.md), amended
2026-11-27, A5): 20,000 simulated studies per row of the **full rule**, every check with the report's interval. The
targets use October's round-3 within-city held-out seed and bootstrap sds (context study, klone job 43403551); the
test floors use the context study's five-seed rerun; the guard uses the backbone study's in-env CurbRamp baseline;
the texture slices are scaled from one run's slice bootstrap. The guard, test floors and texture slices are
simulated at a true change of 0, so their columns are the chance a clause vetoes a real win. These inputs are
estimates from earlier studies, not this one's.

| seeds per model | true effect on every target | Obstacle win | SurfaceProblem win | NoCurbRamp win | guard passes | texture passes | criteria 1–2 only | **study: full rule** |
|---|---|---|---|---|---|---|---|---|
| 3 | +0.000 | 0.025 | 0.024 | 0.025 | 0.989 | 0.968 | 0.002 | **0.002** |
| 3 | +0.015 | 0.210 | 0.085 | 0.084 | 0.989 | 0.968 | 0.039 | **0.038** |
| 3 | +0.030 | 0.632 | 0.218 | 0.197 | 0.989 | 0.968 | 0.250 | **0.239** |
| 3 | +0.050 | 0.966 | 0.499 | 0.446 | 0.989 | 0.968 | 0.707 | **0.676** |
| **5 (registered)** | +0.000 | 0.024 | 0.024 | 0.024 | 0.992 | 0.968 | 0.001 | **0.001** |
| **5 (registered)** | +0.015 | 0.253 | 0.106 | 0.107 | 0.992 | 0.968 | 0.059 | **0.056** |
| **5 (registered)** | +0.030 | 0.730 | 0.304 | 0.311 | 0.992 | 0.968 | 0.408 | **0.390** |
| **5 (registered)** | +0.050 | 0.990 | 0.681 | 0.681 | 0.992 | 0.968 | 0.894 | **0.858** |

Read plainly: **at five seeds the study detects a true +0.05 within-city gain on every target 86% of the time, and
+0.03 39% of the time**; its false-win rate is 0.1%. No setting detects +0.015 on two types (6%): the seed spread of
SurfaceProblem and NoCurbRamp (0.021–0.024) is larger than the bar itself. **A null therefore means "no large
effect", not "no effect".** The guard and the texture screen now cost little (about 1% and 3% chance vetoes); under
the registered point-estimate guard the chance of a WIN at +0.05 was roughly 0.5 at five seeds.

## Slices

`slices.md` reports **every type × severity and type × tag slice** for every arm against the 224 rerun, on `test`
and `test_heldout`, with each slice's training rows and the `thin` flag (< 100 training rows): the seed-mean AUC of
both models, D and the same interval, and how many arm seeds beat the baseline mean. Slices are not corrected for
multiplicity, and only the three texture slices enter the rule. Training rows for the texture slices (round-3 split):
brick/cobblestone 337 train / 77 test / 288 held-out (SurfaceProblem); missing tactile warning 1,482 / 303 / 141
(CurbRamp); paint fading 339 / 78 / 66 (Crosswalk).

## How to run

On the klone login node, from a checkout of this branch, after `analysis/backbone_env.sh` (the same overlay env as the
backbone study):

```bash
analysis/resolution_submit.sh view              # $OUT/data: the five types' pinned files, crops linked
analysis/resolution_submit.sh view smoke        # CurbRamp subsample for the smoke job
analysis/resolution_submit.sh smoke             # 1 job, 2 h: one-epoch runs at 224/448/518, guards, GPU tests,
                                                # bench, report; fails unless SDPA and peak < 36 GB per size
analysis/resolution_submit.sh bench             # 1 job on an A40: latency per crop per size
MAX_PARALLEL=8 analysis/resolution_submit.sh main   # 50 elements: 5 types x {224, 448} x 5 seeds, seed 42 first
analysis/resolution_submit.sh resume            # after the 9:05 timeouts: continue every started, unfinished row
ALLOW_518=1 analysis/resolution_submit.sh r518  # only on Jon's word (J3); needs a cap raise
```

The launcher reuses the backbone study's safeguards: a real 8 MiB write test, free-space checks on scrubbed and
`/gscratch/makelab`, a ledger (`$OUT/resolution_jobs.txt`, copied to `$KEEP`) that counts elements against
`JOB_CAP` (92, J2), a done marker per run, squeue-based skipping of rows already queued or running, and no
`smoke-` tag outside the smoke job. `view` refuses any file whose hash differs from `resolution_inputs.json`. The
Obstacle, NoCurbRamp and Crosswalk pins beyond the backbone study's were hashed on the laptop copy of
`retrain-2026-10/`, whose split files and CurbRamp/SurfaceProblem files equal the klone pins. A mismatch on klone
stops `view` before any GPU job is spent.

Then on the laptop, after copying `$KEEP` back:

```bash
python analysis/resolution_study.py report --split-dir <retrain-2026-10 copy> --runs-dir <keep copy> \
    --public-cities <keep copy>/cities.json --bench <keep copy>/bench_nvidia_a40.json \
    --out docs/resolution-2026-11
```

It writes `decision.md`/`.json`, `runs.md` (per seed, per held-out deployment, uncounted runs with the reason),
`slices.md`, `cost.md`, `env.md` (the 224 rerun against round 3's own predictions at seeds 42–44, where present;
not a gate), `gate.md`
and `provenance.json`. Provenance keys are relative (`split-dir/…`, `runs-dir/…`) with no absolute local paths. A run
is counted only if its records match its tag and the recipe (`consistency`): split hash, seed, `input_res` in the
run key, in the record, in the recorded preprocessing and in the saved processor that scored it, `dinov2-large`,
lr, epochs, best metric, target, per-device batch, gradient checkpointing, env versions, trained weights, and the
loss divided by the steps. Predictions join the split one to one on
`label_uid` (`city:label_id`, `validate="one_to_one"`).

## What adopting 448 would need downstream

- **Serving.** Not checked here: whether sidewalk-ai-api builds its processor from the published
  `preprocessor_config.json` or hard-codes 224. Either way its train/serve parity test and its latency would have to
  be re-run at 448. `publish_to_hf.py` refuses a non-224 run until that is done (`check_backbone`).
- **Model cards and `explain.py`.** `hf_cards.py` writes the 224 preprocessing into every card, and `explain.py`
  assumes the 16 × 16 patch grid of a 224 view; both would need the size.
- **ONNX.** `export_onnx.py` takes its dummy input from the saved processor, so the graph is exported at the run's
  size; its parity check would have to be re-run.
- **Round 4** would train at 448 from the start; the context and backbone arms could then be revisited at 448.

## Threats to validity

1. **Native detail under 448.** About 36–46% of crops per type are under 448 px natively (Obstacle 0.455,
   NoCurbRamp 0.407, SurfaceProblem 0.361, CurbRamp 0.44, Crosswalk 0.441), so 448 upsamples them. 448 can only
   help a crop with detail above 224.
2. **Train/test resolution discrepancy.** `RandomResizedCrop` at scale 0.7–1.0 makes objects appear larger in
   training than at the centre crop of evaluation at any size (Touvron et al., FixRes). The discrepancy is the same
   at every size, so it does not favour an arm. A FixRes-style test-time size sweep is not run.
3. **Recipe fit.** lr 1e-5 and 25 epochs were set at 224. More tokens per image is not more images, so the
   recipe is held, but a larger input may want a different lr; this study does not tune it.
4. **Power** (above): five seeds detect only large effects (+0.05: 0.86; +0.03: 0.39), and the power inputs are
   estimates from earlier studies.
5. **Reused held-out set.** The backbone, context, confident-learning and region-transfer studies read the same
   held-out deployments, so a winning arm's held-out number is optimistic. Round 4's headline should come from fresh
   data.
6. **City–class confound.** Pooled held-out AUC rewards between-deployment offsets; the endpoint is therefore
   within-city, and per-deployment Δ is reported.
7. **Multiplicity in slices.** Many slices, uncorrected; only the three texture slices enter the rule, and only as
   a harm screen.
8. **Environment.** The 224 arm is rerun in the study env, and `env.md` reports its drift from round 3 at seeds
   42–44.
   The torch-gated tests run in the smoke job and by hand, not in CI (no torch there).
9. **Preemption and time limit.** Resumes continue from epoch checkpoints under the same run key; `cost.md` reads
   each run's last attempt only, so a resumed run's step time is from a partial attempt. 448 runs resume once or
   twice and 224 runs never; optimizer, scheduler and sampler state are restored but the augmentation RNG is not.
   That changes the random stream, not its distribution, so it is not a bias.
10. **Storage and purge.** Weights live on scrubbed (21-day purge). `$KEEP` holds the small records needed to
    rebuild every table, but not to re-score a model.

## Hooks on shared files

This branch edits:

- `fine_tune_classifier.py`: `DEFAULT_INPUT_RES`/`INPUT_RES_CHOICES`, `resolution_settings`,
  `recorded_input_res`, `make_image_processor`, `train_crop_size`, `build_train_transform` (the old inline `Compose`, moved; tested equal),
  two spreads in `run_key` (`input_res`, `gradient_checkpointing`), two argparse options and their refusals, the processor and transform lines in `main`, the
  `TrainingArguments` checkpointing spread, and additive `training_run.json` fields (`input_res`,
  `gradient_checkpointing`, `attn_implementation`; `backbone` carries the size).
- `backbones.py`: `input_sizes`, `tokens_at`, and an optional `input_res` on four functions. Every default is unchanged.
- `publish_to_hf.py`: two refusals in `check_backbone` (the record's `input_res`, and the saved processor's resize
  and crop); `tests/test_publish_to_hf.py`: their cases, and the fixture's processor is now the hub's own file.
- `analysis/context_arms.py`: `satterthwaite_all_df` and an opt-in `df="all_terms"` on `seed_mean_delta`; the
  default (`df="seed_terms"`) is unchanged, and a test pins its outputs.

## Decisions that are Jon's

Decided on 2026-11-27 unless marked open; none blocks the smoke job.

- **J1. Seeds. Decided: 5** (Jon, 2026-11-27). Three seeds leave 2 degrees of freedom per variance and could detect
  only a very large effect; five add 10 runs per arm on free `ckpt` time (+27 GPU-h at 224, +74–121 at 448).
- **J2. Job cap. Decided: 92** (2026-11-27): smoke 1 + bench 1 + main 50 + up to 35 resumes (the fifteen 448 rows of
  the three large types twice each, CurbRamp's five once) + 5 spare. The cap counts elements, not hours;
  preemption requeues do not consume it. The 518 stage needs a raise.
- **J3. The 518 arm. Decided: not run** (Jon, 2026-11-29, after reading 448: NO WIN on every target). It would have
  cost 245–423 GPU-h at five seeds.
- **J4. Crosswalk as a texture guard. Decided: keep** (2026-11-27; 10 runs, about 15–18 GPU-h). At 66–78 evaluation
  rows the paint-fading clause will rarely fire, so its value is the descriptive row, not the guard; its type-level
  numbers are descriptive too.
- **J5. Latency threshold. Moot** (2026-12-02): 448 read NO WIN on accuracy, so no cost threshold is needed to
  decide it. None was pre-registered; the A40 table stays descriptive, and a later study that adopts a larger input
  would set one.
- **J6. Reading "the texture slices do not fall". Decided: a harm screen** (2026-11-27): it fails only when the
  seed-mean interval lies wholly below zero on test or held-out, at 99% (A4), so it detects only large harm. A
  point-estimate reading would fail a slice about half the time under no change.
- **J7. Memory fallbacks. Decided as proposed** (2026-11-27): batch 8 × 4, no checkpointing. If the smoke job shows
  a size does not fit, use `GC=1` first, then `BATCH=4`; each is a recorded deviation, in the run key, and counted
  only with `--allow-gc` / `--allow-batch`.
