# Decisions

Choices about the training data that are deliberate, not oversights, with the evidence behind each one and
what would change it. One section per decision, newest first.

## Input size: DINOv2-L stays at 224 px (November 2026)

**Decision.** Validators train and serve at 224 × 224 px (resize to 256, centre-crop 224), as every model since
2025-08. `fine_tune_classifier.py --input-res` defaults to 224, and `publish_to_hf.check_backbone` refuses any other
size.

**Why.** The pre-registered resolution study retrained the round-3 recipe at 448 px against an in-env 224 px rerun,
five seeds per type, and read **NO WIN**: none of the three target types (Obstacle, SurfaceProblem, NoCurbRamp)
gained at least +0.015 within-city held-out AUC, and SurfaceProblem leaned the wrong way (−0.036 [−0.072, +0.000]).
The fine-texture slices that motivated it did not improve. 448 also serves at 3.4× the 224 cost on the API's A40
([`resolution-2026-11.md`](resolution-2026-11.md)). The 518 px arm was not run (Jon, 2026-11-29).

**What would change it.** CurbRamp, a guard and not a target, gained at 448 (+0.037 [+0.009, +0.065], five of five
seeds). That is a lead for round 4's fresh held-out deployments only, judged on gated volume at fixed precision
beside within-city AUC, with the serving cost weighed by Jon.

**Outcome (2026-11-29).** 448 read NO WIN (0 of 3 target types win, 2 needed), so 224 stays
([`resolution-2026-11.md`](resolution-2026-11.md), Result).

## Issue #9's data-generation robustness items: where each was resolved (November 2026)

Issue [#9](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/9) collected six gaps in
`data_generation.py` from the [October audit](audit-2026-10-14.md). Each is now a code change or a recorded decision;
this is where each one lives (checked against master at 97aa718).

1. **Out-of-frame labels.** Code change, PR [#25](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/25):
   `equirectangular_point_to_perspective` is gone; `render_label_view` renders a view centred on the label with
   `sidewalk_panorama_tools.geometry.label_view`, and `create_perspective_crop` reads depth at the view centre
   (`VIEW_SIZE // 2`), so no label can index outside the frame. (The `--job-window-crops` path cuts no view; a label
   outside its pano is skipped there as `out_of_frame`.) A crop that runs past the view edge is cut short and
   recorded (`clipped`). The one way a click can still leave the sphere, a Panoramax pitch-only offset past a pole, is
   skipped with its own status (`panoramax_pitch_offset_past_pole`) before any panorama is read, PR
   [#96](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/96).
2. **AI-authored labels.** Decision, issue [#79](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/79)
   (the "AI-placed labels" section below), implemented in PR
   [#90](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/90): they enter training only with
   `--include-ai-labels` and tagged (`author = ai` in the manifest), and `ai_label_holdout.py` carves a held-out share
   before selection under either setting.
3. **Tilt mis-centering.** Code change, PR [#25](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/25):
   human-authored GSV labels with a DB pose are rendered with the rig-tilt correction from the label's
   `camera_pitch`/`camera_roll` at `--tilt-beta` (default `DEFAULT_TILT_BETA = 0.95`). The mis-centering was measured
   on [sidewalk-panorama-tools#54](https://github.com/ProjectSidewalk/sidewalk-panorama-tools/issues/54) and the 0.95
   on [sidewalk-panorama-tools#191](https://github.com/ProjectSidewalk/sidewalk-panorama-tools/issues/191).
   AI-authored labels (placed on the rig image; manifest `pose_source = rig_frame`) and GSV labels without a stored
   pose (`pose_source = none`, reason `gsv_no_db_pose` in `generation_run.json["pose_counts"]`) are rendered
   uncorrected. The pose per
   provider (`crop_pose.pose_for_row`) came with PR [#81](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/81);
   serving applies the same correction in
   [sidewalk-ai-api#17](https://github.com/ProjectSidewalk/sidewalk-ai-api/pull/17).
4. **Non-GSV providers.** Code change: panoramas are read only from the pano store (`read_store_panorama`), PR
   [#28](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/28), and Mapillary and Panoramax labels are kept
   and cropped with their provider's pose, PR [#81](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/81)
   (the "Labels on Mapillary and Panoramax imagery are kept" section below), with the Panoramax pose limits of PR
   [#96](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/96). Any other provider is dropped and counted
   as `unsupported_source`.
5. **Thread pool against Google.** Code change, PR [#28](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/28):
   the tile fetcher and its `ThreadPoolExecutor(max_workers=100)` were removed, so `data_generation.py` makes no
   request to Google and has no thread pool. Its only network calls are the `/v3/api/cities` listing and one
   `rawLabels` CSV per city, each in sequence with one retry (none when `--rawlabels-cache` holds `cities.json` and
   every city's CSV and `--refresh-cities` is not given), and, with `--mapillary-token-env`, sequential Mapillary Graph
   API lookups whose answers are cached. There is no rate to measure here any more.
6. **Broad `except` and failure categories.** Code change, PR
   [#25](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/25): the `except Exception` block in `main`
   re-raises what `is_fatal` classes as fatal (broken invariants, CUDA and out-of-memory errors, a pano store that
   stopped answering); any other exception prints its traceback
   (`traceback.print_exc`) and records the row as `error:<ExceptionType>`, and 50 in a row stop the run. The end-of-run
   summary prints `status counts:` by category for the rows this run attempted (`ok`, each `error:*` type, `no_pano`,
   `bad_pano`, `size_mismatch` (#144), the `panoramax_*` skips, with `--job-window-crops` the `dims_mismatch`/`out_of_frame` skips, and
   `skipped (already ok)`), and the manifest's `status` column is the cumulative record over every run. Pinned by
   `tests/test_generation_run.py::test_non_fatal_errors_are_counted_by_category_with_their_traceback`.

## The deployment prior is the ≥ 2-vote human majority, not the training margin rule (November 2026)

Issue [#56](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/56).

**Decision.** `deployment_priors.json` records the pre-downsampling class counts under four vote rules
(`data_generation.PRIOR_RULES`: `margin`, `symmetric3`, `symmetric2`, `majority2`), and its top level, which
`calibration/calibrate.py` reweights to by default, is `majority2`: at least two decisive human votes, majority wins,
ties left out, for all five validated types, Obstacle included (Jon, 2026-11-12). The training set keeps the
margin rule. The Disagree hold-back stays. This change records and reports;
the served maps are refitted in a separate PR after the numbers are read.

**Why.** The margin rule is asymmetric (`incorrect` at net Disagree > 1, `correct` at net Agree > 2), so counted under
it the incorrect share was 37 / 36 / 32% for NoCurbRamp / Obstacle / SurfaceProblem where the ≥ 2-vote majority on the
same labels gives 22 / 25 / 18%. The majority is what the website treats as a settled label. Under the majority prior
the round-3 NoCurbRamp Agree gate covers 0.71 of the test split instead of 0.44, and NoCurbRamp Disagree no longer
clears at all. On production outcomes since round 3 went live, the human majority confirms 94.5–100% of the gated
Agree votes; for Obstacle (94.5%, interval 0.904–0.969) the margin-prior and majority-prior maps both claim at or
above the interval's top, and their gap is smaller than its width, so production does not separate them there. Numbers:
[`deployment-prior-2026-11.md`](deployment-prior-2026-11.md).

**What would change it.** A map fitted on the revision's own production outcomes (`calibrate_from_production.py`)
supersedes any vote-rule prior for that type; Obstacle is the first type to get one, once enough human votes on
its round-3 verdicts have accumulated. A symmetric TRAINING rule would also
change the val classes the reweighting assumes, which is #56's second, still open, question.

## AI-placed labels: included only tagged, with a held-out evaluation slice (November 2026)

Issue [#79](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/79).

**Decision.** AI-placed labels (the `SidewalkAI` account's RampNet curb ramps) may enter training only tagged
`author = ai`, and only with `--include-ai-labels`. Whichever way that flag is set, `data_generation.py` first holds a
seeded share of the eligible AI-placed labels out of the pool, BEFORE `select_training_labels`, and writes them to
`<out>/<type>/ai_label_holdout.csv`; no run may consume every rejected AI label. `generation_run.json["ai_labels"]`
records the policy (`included_tagged` or `excluded`), the fraction, the hash salt and seed, the held-out, included
and eligible counts per deployment and class, and the file's sha256. `evaluate.py` reports AI-placed test rows as an
`ai_authored` slice of their own, never only pooled with human rows.

**Why.** Round 3 ran with `--include-ai-labels`, and the selection keeps every `incorrect` row, so it trained on all
29 lead-rejected Vancouver AI labels and left none to measure the validator on
([`ai-labels-2026-10.md`](ai-labels-2026-10.md)). Whether training on AI labels helps the validator judge AI labels,
or teaches it RampNet's own mistakes, is the feedback-loop question of
[SidewalkWebpage#5790](https://github.com/ProjectSidewalk/SidewalkWebpage/issues/5790); answering it needs AI labels
that neither arm trained on.

**How.** `ai_label_holdout.py`: an AI-placed label is held out when its panorama's draw,
`sha256("ai-holdout:<seed>:<city>:<pano_id>")` (first 12 hex digits, as a fraction), is below `--ai-holdout-frac`.
Every AI label on a panorama goes the same way, so the `included_tagged` arm never trains on a panorama that holds a
held-out AI label. The draw depends only on the panorama, so new votes move at most the labels they touch, and the salt
keeps it independent of the correct-class downsample. Every AI-placed label is a candidate, rejected ones included.
Deployment × class × tier strata are recorded (`stratum` in the file), not enforced: each gets about the fraction in
expectation only, because exact shares would make one label's membership depend on the rest of the pool.
`--ai-holdout-frac 0` means no hold-out; it exists to reproduce a selection made before #79 exactly, is never the
default, and is still recorded (`holdout_frac: 0`, an empty file). Two choices, both judgements:

- **Fraction 0.5.** About half of the ~180 eligible rejected AI labels go to evaluation and half to training. The
  with/without ablation is the point of the held-out set, so evaluation power is weighted equally with training rows.
  It is one flag.
- **Carved under both policies.** Without `--include-ai-labels` the held-out rows would have been dropped anyway, so
  an existing run's selection hash does not move, and the two ablation arms score the identical held-out labels.
  The cost: every run now writes an `ai_label_holdout.csv` (empty when the pool has no AI label).

**Why per panorama.** A per-label draw, the first version, left held-out labels on panoramas whose other AI labels
trained in the `included_tagged` arm, which biases the ablation towards that arm: on the October pull (seed 42, frac
0.5, the two lead accounts as experts) up to 295 of 570 held-out Laurens labels (52 %), 78 of 481 in Richmond and 13 of
745 in Vancouver. Keyed on the panorama, the same data holds out 1,870 of 3,659 eligible AI labels (178 `incorrect`):
Laurens 580 correct / 54 incorrect, Richmond 471 / 22, Vancouver 728 / 15, and none of them shares a panorama with a
training AI label. Human labels on those panoramas still train in both arms.

**What would change it.** The round-4 CurbRamp ablation ([`ai-label-holdout-2026-11.md`](ai-label-holdout-2026-11.md)):
if training with tagged AI labels does not raise the AUC on the held-out AI labels over training without them, the
default should become `excluded` with no AI rows at all; if it clearly does, the fraction can drop.
## NoSidewalk training verdicts are decided per block face, with a face-size prior (November 2026)

Issue [#42](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/42), phase A;
[`nosidewalk-2026-11.md`](nosidewalk-2026-11.md) has the numbers.

**Decision.** For NoSidewalk (`data_generation.py --verdict-unit face`), labels the label rule leaves undecided take
their block face's verdict: >= 2 distinct human validators one way and none the other (`face_margin`), else an
uncontradicted expert on the face (`face_expert`); a contradicted face decides nothing, and the label rule is never
overridden. At most 5 labels per face and class are kept (lowest `label_rank`). The split groups by face joined with
its panoramas (`split_data.py --group-col face_id`). The deployment prior is the face-size method of
`calibration/nosidewalk_prior.py`, not the margin-rule count. The default for every type stays `--verdict-unit
label`.

**Why.** SidewalkWebpage validates NoSidewalk per face and settles a face at two agreeing human votes
(`SettledMargin = 2`, `FaceSettledSupport = 2`), so the label rule's third net Agree vote rarely arrives: 1,579 labels
sit at exactly (2, 0) and the label margin rule finds 79 / 80 in 237,291 labels (2026-11-05). Pooling by face does not
mix classes: of the 1,131 faces carrying label-rule verdicts, 11 carry both. Distinct validators rather than summed
votes, because one person voting on three labels of a face is one judgment; the training rule keeps 530 of the
census count's 590 incorrect labels, but only 23 of Tucson's 73. The cap keeps one 30-label face
from being 5 % of the negatives. The face split, because consecutive panoramas along a face show the same stretch.

**The prior.** The margin-rule labels are a queue-biased sample (the queue serves lone-labeler faces first, where
false calls concentrate). SidewalkWebpage [#5222](https://github.com/ProjectSidewalk/SidewalkWebpage/issues/5222)
measured against Seattle's sidewalk inventory that a NoSidewalk face is right 69 % / 80 % / 84 % with 1 / 2 / 3+
labels; weighted by the labels-per-face shares of production labels this gives P(correct) = 0.831 (2026-11-05),
written as pseudo-counts. Caveats: one city, a per-face measurement applied per label, an inventory with its own
errors.

**What would change it.** The pilot (phase B) failing the serving bar for reasons the face rule causes (e.g. face-rule
negatives scoring differently from label-rule ones); SidewalkWebpage changing its settling policy or counting the
AI's vote toward `FaceSettledSupport`; production outcomes for AI NoSidewalk votes, which would replace the
Seattle-based prior.

**Outcome.** Pilot (2026-11-05): whole-view crops (`--fixed-crop-half-px 1024`) for NoSidewalk; not served yet; see
[`nosidewalk-2026-11.md`](nosidewalk-2026-11.md#results).

## Labels on Mapillary and Panoramax imagery are kept, with a per-provider pose (October 2026)

Issue [#72](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/72), step 1. **Supersedes** the section
"Labels on non-GSV imagery stay out of training (October 2026)" below.

**Decision.** `data_generation.py` no longer drops labels whose `pano_source` is `mapillary` or `panoramax`. Any other
provider (Infra3D exists) is dropped as `unsupported_source`. For each human label `crop_pose.pose_for_row` reads the
panorama's pose the way its provider stores it and decides how much of it the crop corrects, which depends on whether
that provider's viewer stored the click in the level frame or the rig frame. A label with no usable pose is rendered
uncorrected and counted, not dropped. The manifest gains `pose_source`, `pose_pitch`/`pose_roll` (the pose in the
geometry package's sign, recorded even where the crop is not corrected, because serving and the image estimator need
it) and `click_lat_offset_deg`. `camera_pitch`/`camera_roll` stay the database columns as stored, and `tilt_beta` is
the beta the crop was rendered with. `generation_run.json` records `source_beta`, `mapillary_api` (true only when a
Graph API lookup actually ran) and per-provider `pose_counts`. `source_beta` and `mapillary_api` are resume settings.

**Why the original reason no longer holds.** The pano store has held Mapillary and Panoramax panoramas since September
2026 (ProjectSidewalk/SidewalkWebpage#4865), sidewalk-ai-api reads that store before Google, and the round-3 CurbRamp
validator, never trained on Mapillary, scored AI-placed Mapillary labels at AUC 0.98 (Richmond) and 0.93 (Laurens) on
rig-frame crops (#69). What was missing was the per-provider pose and frame, below.

The geometry package's sign is pitch > 0 = nose down, roll > 0 = left side up, with a level-frame click off the rig
pixel by beta · T(b), T(b) = pitch cos b + roll sin b.

| `pano_source` | `pose_source` | Pose (package sign) | Crop correction | Why |
|---|---|---|---|---|
| gsv | `gsv_db` | DB `camera_pitch`/`camera_roll` unchanged | beta 0.95 (`--tilt-beta`), as before | GSV viewer clicks are level-frame; beta measured (sidewalk-panorama-tools#54) |
| mapillary | `mapillary_db` | DB (−`camera_pitch`, +`camera_roll`); refused past 45° tilt | **none (beta 0)** | the click is stored in the rig frame (below) |
| mapillary | `mapillary_api` | Graph API `computed_rotation` → `mapillary_pitch_roll` → (−pitch, +roll), only with `--mapillary-token-env` and no complete DB pose | **none (beta 0)** | same |
| panoramax | `panoramax_db` | DB (−`camera_pitch`, +`camera_roll`), both non-zero | beta 1.0, **unmeasured** | the only case the viewer levels the sphere |
| panoramax | `panoramax_db` | pitch only: (−`camera_pitch`, —) | latitude shifted back by `pers:pitch` (`click_lat_offset_deg`), no tilt | not levelled, but the viewer adds `pers:pitch` to the click |
| panoramax | `panoramax_db` | roll only: (—, +`camera_roll`) | none | not levelled, click rig-frame |
| panoramax | `none` | both non-zero and past 45° combined tilt (`panoramax_db_over_tilt`) | **label skipped**, status `panoramax_over_tilt` | not a rig pose, but the viewer levelled the click by it, so neither a levelled nor an uncorrected crop would be on the feature |
| panoramax | `panoramax_db` | pitch only, click within `pers:pitch` of a pole | **label skipped**, status `panoramax_pitch_offset_past_pole` | the rig latitude is past the pole, so the crop has no centre |
| any | `image_estimate` | *reserved* for the image-based tilt estimator (ProjectSidewalk/RampNet PR 273) | — | not implemented |
| any | `none` | no usable pose (Panoramax 0/0 or absent, Mapillary with no pose or a refused one, …); reason counted | none | |
| (AI label) | `rig_frame` | — | none, as before | placed on the rig image |

**Mapillary clicks are stored in the rig frame, so Mapillary crops are not corrected.** `MapillaryViewer.getPov`
(SidewalkWebpage `frontend/js/common/pano-viewer/MapillaryViewer.js`) builds the view's heading and pitch from
`currCenter`, MapillaryJS's `getCenter()`: the viewport centre in the original image's basic (rig-frame) coordinates.
`Label.js` then derives `pano_x`/`pano_y` from an offset around that pov (`util.pano.povToPanoCoord`). So the stored
point is the rig pixel, exactly at the viewport centre and approximately off it. Correcting it with beta 1.0, as the
first version of this change did, would have moved every posed Mapillary human crop off the feature by about T(b)
(median about 3°, p90 up to 12°). Issue #72 step 2 measures beta on Mapillary; the expectation is about 0. The pose is
still read, converted and recorded, because sidewalk-ai-api and the image estimator need it.

**Panoramax levels only when both angles are non-zero.** `PanoramaxViewer` stores `pers:pitch || 0` and
`pers:roll ?? undefined` unchanged, and applies `sphereCorrection` only when both are non-zero (mirroring Panoramax's
own viewer, which distrusts a lone angle). In that case the click is level-frame and the crop is corrected with beta
1.0: the viewer levels the whole sphere, so the full tilt is assumed, but it is **unmeasured**. When the sphere is not
levelled, `getPov` adds `pers:pitch` to the view pitch (`PanoramaxViewer.js`, `#cameraPitch`), so a pitch-only pose
stores the rig latitude plus `pers:pitch`. The crop is cut at the rig pixel by subtracting it (`click_lat_offset_deg`).
No Bayonne label has a pitch-only pose today (75 labels: 31 pitch 0 with roll NULL, i.e. absent; 22 at 0/0; 22 with
both non-zero). A roll-only pose adds nothing: the click is rig-frame. A 0/0 or absent pose (the viewer stores absent
as pitch 0, roll NULL) is no measurement and gets `none/panoramax_zero_or_absent_pose`. Angles are wrapped to
[−180, 180).

**Panoramax guards (November 2026).** A Panoramax pose with both angles non-zero past `MAX_POSE_TILT_DEG` (45°, the
Mapillary cap, strict `>` on the combined tilt `acos(cos p cos r)`) is refused with reason `panoramax_db_over_tilt`,
and the label is skipped with status `panoramax_over_tilt`. That is the only case the viewer levels, so it is the only
one an implausible pose can corrupt: levelling by it would put the crop into the sky, and unlike a refused Mapillary
pose the click is not rig-frame, so an uncorrected crop would be off the feature too. Pitch-only and roll-only poses
are not capped (Jon's decision on PR #96): a roll-only click is rig-frame whatever the angle, and a pitch-only pose is
an exact latitude shift at any size, backstopped by the pole guard. A pitch-only click within `pers:pitch` of a pole would land outside [0, 1] once the offset is taken out (`label_view`
raised, and the row counted as `error:`); it is skipped with status `panoramax_pitch_offset_past_pole` instead of
being clipped. Both are decided before the panorama is read, so a skip costs no decode and wins over a missing
panorama. Neither status is `ok`, `error:*` or a missing-pano status, so they print no traceback, do not count toward
the consecutive-error or consecutive-missing stops or `--max-missing-frac`, and a resume retries (and skips) them
again. `retype.py crops` applies the same skips. Bayonne tops out
at |pitch| 20.2° and |roll| 8.5° (about 21.9° combined) and has no pitch-only pose, so neither guard changes a row
today; `--job-window-crops`, which uses neither the pose nor the offset, is never skipped by them.

**The signs were measured on pixels** (`tests/test_pose_levelling.py` with its fixtures, and
`analysis/pose_levelling.py` for the wider Mapillary set). Each panorama is resampled into the gravity frame through
the package's own `tilt_matrix` at the stored pose under each of the four sign readings, and the lean of its
near-vertical edges is measured (the vertical-edge estimator of sidewalk-panorama-tools
`reports/scripts/tilt_frame.py`). The right reading flattens the lean profile; the wrong ones add tilt. Median lean
amplitude, degrees:

| Set | n | before | (+p, +r) | (+p, −r) | **(−p, +r)** | (−p, −r) |
|---|---|---|---|---|---|---|
| Panoramax fixtures (Bayonne FR, Etalab 2.0) | 8 | 4.98 | 6.43 | 7.22 | **0.42** (best on 8/8) | 4.15 |
| Mapillary fixtures (Richmond VA, Laurens IA, CC BY-SA 4.0) | 6 | 3.59 | 4.46 | 5.72 | **0.31** (best on 6/6) | 4.85 |
| 80 Mapillary panoramas (40 per city: 20 most tilted + 20 at random, DB pose present; `docs/pose-levelling-2026-10/mapillary-80.json`) | 80 | 1.82 | 1.98 | 2.73 | **0.95** (best on 52) | 2.32 |
| the same, tilt ≥ 5° | 46 | 2.45 | 2.34 | 3.55 | **0.88** (best on 36) | 3.41 |

So **both website viewers store pitch positive nose UP and roll in the package's sign**: the opposite pitch sign from
GSV's DB column. For Panoramax this agrees with the desk check (sidewalk-panorama-tools
`reports/2026-10-06-non-gsv-levelling.md`: streetlevel pitch = −`pers:pitch`, roll = +`pers:roll`). For Mapillary,
`MapillaryViewer.extractPitchRoll` computes pitch as `asin(forward_up)`, the elevation of the forward axis. The test
pins the physical sign of the stored pose, which is what serving and any future beta need. It does not pin the sign
PhotoSphereViewer's `sphereCorrection` applies to the Panoramax view; measuring beta on Panoramax would close that.

**Mapillary DB pose = the parse of `computed_rotation`.** On the 80 panoramas above, the DB `camera_pitch` and
`camera_roll` equal `crop_pose.mapillary_pitch_roll(computed_rotation)` to within 3e-14 degrees, roll with the same
sign, so `mapillary_db` and `mapillary_api` take the same conversion. (The port was also checked against the
auto-labeler's own derived poses on 4,999 panoramas of another Mapillary deployment: within 1.3e-14 degrees, and the
same 22 over-tilt refusals.) Since SidewalkWebpage#5725 the server fills an empty Mapillary pose from the same vector,
so a DB pose no longer means a person viewed the panorama. The website had no over-tilt cap before 2026-10-21, so a
DB pose past 45° is refused like an API one (`mapillary_db_over_tilt`).

**Caveats.**

- One of the 80 Mapillary panoramas (Richmond, 11000 px wide, stored tilt 17.6°) reads as already level (lean
  amplitude 0.85° before, about 7° after levelling under every reading). Its pixels and its `computed_rotation`
  disagree. With Mapillary at beta 0 no crop is affected, but a serving path or estimator that uses the pose would be.
  How common this is per contributor or camera is not measured.
- `mapillary_api` needs a token (`--mapillary-token-env MAPILLARY_ACCESS_TOKEN`); answers are cached in
  `<out>/<label_type>/mapillary_rotations.json`, and a lookup without an answer stops the run before any crop is cut.
  With Mapillary at beta 0 it only adds the recorded pose; it changes no crop.
- `deployment_priors.json` now pools human labels from every supported provider, while production still sends the
  validator GSV labels only. No effect on the 2026-10-17 snapshot, where no non-GSV label meets the default rule.
- Serving: sidewalk-ai-api must apply the same per-provider pose and frame before a model trained on these crops sees
  Mapillary or Panoramax traffic (issue #72 step 3), and SidewalkWebpage still sends GSV labels only (step 4).
- `analysis/sidewalk_seg.py` re-renders from `camera_pitch`/`camera_roll` with GSV's convention, so it refuses a
  sample with non-GSV rows. `analysis/serving_parity.py` is GSV-only by construction.

## Every performance study is sliced by severity and tag (October 2026)

The seven label types are coarse. The severity a labeler picks and the tags they add carry far more of what is in
the crop: a CurbRamp tagged `missing tactile warning` or `surface problem`, a Crosswalk tagged `paint fading` or
`brick/cobblestone`. A model can do well on a type overall and badly on one of these. So every performance study
reports label type × severity and label type × tag next to its comparative baseline:

- **Model evaluations.** `evaluate.py` writes the slices by default (`metrics.json` `slices`, `slices.md`).
- **Retrain reports.** `analysis/retrain_report.py` gives them for the new model and, from `predictions_prod.csv`
  (`evaluate.py --checkpoint <served model> --tag prod`), round 3 against production on the same rows, with a
  panorama-resampled interval on the difference.
- **Scoreboard.** `analysis/vlm_scoreboard.py` takes its slice rows, gates, panorama-bootstrap intervals and paired
  differences against round 3 from `analysis/slices.py`
  ([#70](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/70)), and adds per-split and within-city
  AUC. Its tag rows keep every tag with at least 30 crops of the type.
- **Production measurements.** They report the same slices against human votes.

**How the slices are counted.**

- A label with several tags counts once per tag.
- Missing severity and untagged labels are their own `(none)` slice, never dropped.
- Rates on fewer than 30 labels are left blank; the count is still shown. An AUC also needs at least 8 labels of
  each class.
- Each slice reports its largest one-deployment share, so a slice that is mostly one city's labels is visible.
- Intervals are not corrected for the number of slices: read a table of them as a screen.

**Where we need more data.** Each slice carries its training-row count, and fewer than 100 is flagged `⚠ thin`.

The implementation is [`analysis/slices.py`](../analysis/slices.py). New experiments should carry `severity` and
`tags` through to their outputs so the slices can be computed. `split.csv` has them since round 3.

## Labels on non-GSV imagery stay out of training (October 2026) — superseded

**Superseded by "Labels on Mapillary and Panoramax imagery are kept, with a per-provider pose (October 2026)" above
([#72](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/72)).** Kept
as the record of why the drop existed.

Issue [#9](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/9), item 4.

**Decision.** `data_generation.py` keeps dropping labels whose `pano_source` is not `gsv`, before selection.
They are counted as `non_gsv` in the "dropped for unusable pano geometry" line, which is printed after loading
and again in the end-of-run summary. In the 2026-10-17 rawLabels pull that is every label in three of the 41
public deployments: Richmond VA (13,348, Mapillary), Laurens IA (3,458, Mapillary) and Bayonne FR (75,
Panoramax). No other city has any.

**Why.** Reading the panoramas is not the problem. The pano store holds Mapillary and Panoramax panoramas
under the same `<city_id>/<pano_id[:2]>/<pano_id>.jpg` layout, and `read_store_panorama` would read them.
The problem is putting a crop on the right pixel. The crop is cut at the stored `pano_x`/`pano_y` after a
rig-tilt correction, and the size of that correction (`--tilt-beta`) was measured for GSV only
([sidewalk-panorama-tools#54](https://github.com/ProjectSidewalk/sidewalk-panorama-tools/issues/54)). The
pano-store desk check for the other two sources
([sidewalk-panorama-tools#190](https://github.com/ProjectSidewalk/sidewalk-panorama-tools/issues/190), report
`reports/2026-10-06-non-gsv-levelling.md` from
[sidewalk-panorama-tools#210](https://github.com/ProjectSidewalk/sidewalk-panorama-tools/pull/210)) found:

- **Panoramax** panoramas are not gravity-levelled when they carry a non-zero pose. Their pose is the STAC
  `pers:pitch`/`pers:roll`, with a measured sign convention different from GSV's: streetlevel pitch = −`pers:pitch`,
  roll = +`pers:roll`. The Project Sidewalk viewer levels these panoramas before the click, so the stored `pano_y`
  is expected to be off by the full tilt (β = 1), not GSV's ~0.95. The median tilt amplitude on Bayonne's labelled
  posed panoramas is about 5°, and four of 16 are at 10° or more. Panoramas with exactly one non-zero angle take a
  different viewer code path, which would need its own handling.
- **Mapillary** is unmeasured: the check had no API token, so it saw no pixels. The pose would come from the
  Graph API `computed_rotation`. Project Sidewalk's own copy (`camera_pitch`/`camera_roll`) is null for most
  panoramas: 313 of 9,282 in Richmond and 863 of 4,579 in Laurens have one.

Applying the GSV correction to these labels would put many crops off the feature, by a few degrees on Panoramax
and by an unknown amount on Mapillary. Serving does not need them either: SidewalkWebpage sends the validator GSV
labels only, on both of its paths, and sidewalk-ai-api's download fallback fetches GSV panoramas only. So there is
no production traffic from these sources to match.

**What would unblock it.**

1. A per-source pose reader in `sidewalk_panorama_tools.geometry`, used by `label_view`: Panoramax from
   `pers:pitch`/`pers:roll` with β = 1 and the single-angle case, and Mapillary from `computed_rotation`.
2. A crop-level check like #54's, in each source, showing that labels land on the corrected pixel.
3. Serving those sources in sidewalk-ai-api with the same correction, so training and serving cut the same crop.

Once all three land, remove the `non_gsv` check from `valid_geometry` and record `pano_source` (already a manifest
column) so the new rows can be ablated.

## Crop size: Depth Anything V2 ViT-B (vKITTI) and 6100, pending the issue #21 runs (November 2026)

**Decision.** Crops stay sized `int(6100 / depth_m)` with the ViT-B metric checkpoint the API serves.

**Why.** On CurbRamp, depth sizing beat a fixed size in the training deployments (+0.014 AUC [+0.007, +0.021],
[#51](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/51)); this was not shown for unseen
deployments (+0.009 [−0.006, +0.025]). The depth model's scale has been compared with one thing so far, a
flat-ground reference that is an assumption and not a measurement (a 2.5 m camera, level ground, a label on the
ground). Relative to that reference, the ViT-B depth is 2.66× the flat-ground distance at the median
(n = 63,672); if the reference is about right, 6100 corresponds to a crop about 4.5 m wide at the label. This is a
ratio to a reference, not a measured error of the depth model. The encoder, the constant and Google's depth map as
a second reference are compared in [`depth-ablation-2026-11.md`](depth-ablation-2026-11.md) under rules written
after that flat-ground result was known and before those runs.

**Clipping at the view edge is not studied further:** with label-centred views it needs `depth_m` under about
5.95 m, 38 of 64,465 round-3 crops (0.06 %).

**What would change it.** Rules R1 to R3 of that note.

**Outcome so far (2026-11-29).** R3's constant sweep, stage 1 (CurbRamp and SurfaceProblem, 4000 / 6100 / 8000,
five seeds), read `no_change`: no arm passed for either type, so 6100 stays and stage 2 was not triggered
([`crop-constant-2026-11.md`](crop-constant-2026-11.md), section 8). R1 (the encoder) and R2 (Google's depth) are
still open.
