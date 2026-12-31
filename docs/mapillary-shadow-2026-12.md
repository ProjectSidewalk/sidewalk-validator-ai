# Mapillary shadow scoring: the served validators on human-placed Mapillary labels (December 2026)

**Status:** scored 2026-12-17 UTC on klone with `analysis/mapillary_shadow.py` (jobs 44276432 stage, 44276433 crops +
score); tables in [`mapillary-shadow-2026-12/tables.md`](mapillary-shadow-2026-12/tables.md), per-label results in
[`mapillary-shadow-2026-12/per_label.csv`](mapillary-shadow-2026-12/per_label.csv). Run directory (private, not in the
repo): `~/Data/mapillary-shadow-2026-12/run/` on the Mac, `/gscratch/makelab/jfroehli/mapillary-shadow-2026-12/` on
klone. The reference is the human votes already on the server,
plus one masked packet rated on 2026-12-22.

**In short.** The four Mapillary deployments hold 2,546 human-placed labels of the five AI types on 965
panoramas, and **every panorama is in the lab store**, so no label would become a permanent AI failure today. Served
exactly as SidewalkWebpage#6213 would serve them, the AI would vote **Agree on 1,506 (59%) and Unsure on 1,040**. It
cannot vote Disagree, because the shipped maps hold Disagree back. Only **202 labels have a usable human reference, and
just 17 of them are human-rejected**. On those, the AI's Agree votes are right 51 of 52 times for CurbRamp, 26 of 26
for SurfaceProblem and 30 of 31 for Crosswalk. NoCurbRamp and Obstacle cast no Agree on a referenced label at all.
**No type shows evidence of failure, and none is supported either:** every type is `underpowered`. The human base rate
is 95–97% where the AI votes, so these precisions are indistinguishable from an always-Agree rule, and most references
are one vote on a lead-placed label. The AI never votes Agree on the 12 labels whose human votes are mostly Unsure.
Levelling the crop with the SfM pose changes the vote on 6% of tilted labels, in both directions, with no precision
gain, so serving without levelling is fine. No nadir or levelling pre-filter is needed.

**The masked packet, rated 2026-12-22** ([results](#masked-packet-rated-2026-12-22)). A project lead called 86 of the
packet's 87 AI Agrees correct, SurfaceProblem 24 of 25, so no type trips the hold rule set before rating. But that lead
had placed 93 of the 137 labels, and all 35 SurfaceProblems came from project leads.

**Recommendation:** merge for CurbRamp and Crosswalk, which are on the same footing as GSV, and for NoCurbRamp and
Obstacle, where the AI barely votes. For SurfaceProblem the evidence is thin: 23 of its 25 rated Agrees were on the
rater's own labels, and it is the type with the weakest record on unseen GSV deployments (AUC 0.71, Agree precision
0.88). The repo owner has decided to turn it on anyway and check it again later
([details](#recommendation-for-sidewalkwebpage6213)).

## Question

[SidewalkWebpage#6213](https://github.com/ProjectSidewalk/SidewalkWebpage/pull/6213) (draft) lifts the GSV-only filter
on AI validation, so the nightly sweep sends **human-placed Mapillary labels** to sidewalk-ai-api with
`coord_frame=rig` and no pose: the website stores a Mapillary click as an original-image (rig-frame) pixel
([#72](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/72),
[#81](https://github.com/ProjectSidewalk/sidewalk-validator-ai/pull/81)). `ai-validation-enabled` is already `true` for
richmond-va, laurens-ia, juneau-ak and evansdale-ia, so those deployments start receiving AI votes the night it deploys.
The evidence the PR cites ([`ai-labels-2026-10.md`](ai-labels-2026-10.md): AUC 0.98 Richmond, 0.93 Laurens) is the
CurbRamp validator on **detector-placed** curb ramps judged mostly by the project leads. It says nothing about the
other four types, nor about human errors, which are subtler than a detector's. This study scores every human-placed
Mapillary label of the five AI types with exactly what would be served, so the vote the AI would cast on each is known
before any is cast.

## Data

`analysis/fetch_all.py --cities` pulled fresh public `rawLabels` for the four deployments on 2026-12-17 UTC
(2026-12-16 Pacific); `select` kept every label that is **not** by the `SidewalkAI` account (the export's
`label_source` agrees on every row), of the five AI types, on a `mapillary` panorama. Evansdale's export holds only
NoSidewalk labels, so it contributes nothing; Juneau's 53 labels have no human vote at all.

**Reference.** Human votes only (`validator_type == "Human"`; the AI validator has never voted on a Mapillary label:
no row carries an `ai_assessment`). Each label gets one status: `unvoted`; `Unsure-dominant` (Unsure ≥ Agree +
Disagree, reported separately and never read as Agree, so "1 Agree, 3 Unsure" is not a confident reference); `tie`;
else the Agree or Disagree majority. Precision and AUC use the majority labels only.

| type | labels | panos | referenced (Agree / Disagree maj.) | Unsure-dominant | unvoted | lead-placed | lead share of votes |
|---|---:|---:|---:|---:|---:|---:|---:|
| CurbRamp | 931 | 326 | 76 (72 / 4) | 1 | 854 | 82% | 30% |
| NoCurbRamp | 201 | 117 | 42 (34 / 8) | 8 | 151 | 84% | 16% |
| Obstacle | 68 | 57 | 8 (6 / 2) | 0 | 60 | 79% | 25% |
| SurfaceProblem | 1,176 | 646 | 39 (38 / 1) | 2 | 1,135 | 96% | 81% |
| Crosswalk | 170 | 90 | 37 (35 / 2) | 1 | 132 | 61% | 7% |

By city: Laurens has 1,992 labels (5760×2880 GoPro Max), Richmond 501 (four rigs, mostly 11000×5500), Juneau 53
(8000×4000, **no human vote on any label**), and Evansdale none. There are no ties. The per-city table is in
[`tables.md`](mapillary-shadow-2026-12/tables.md).

Three facts about this reference matter more than any metric below:

- **It is tiny.** 202 labels (8% of 2,546) have an Agree or Disagree majority, and only 17 are human-rejected: 4 CurbRamp, 8
  NoCurbRamp, 2 Obstacle, 1 SurfaceProblem, 2 Crosswalk. With so few rejections no type has an AUC except NoCurbRamp
  (8), and no Agree precision can be certified (see "Evidence classes" below).
- **It is one vote and mostly the leads' labels.** 197 of the 202 referenced labels carry exactly one vote. The two project leads placed 61–96% of the labels of
  each type (96% of SurfaceProblem, nearly all of them in Laurens) and cast 7–81% of the votes on them (81% for
  SurfaceProblem). So for SurfaceProblem, the reference is largely the leads judging their own deployment's labels. The lead accounts are configured through the
  `STAFF` environment variable (the `EXPERTS` form) and never named here.
- **It is not a random sample.** Labels reach a validator through the validation queue; the voted-vs-unvoted table
  below compares the AI's scores and the flag rates of the two groups.

## Method

1. `select` (Mac): the label set, its inventory and flags, the list of unique panoramas to stage
   (`stage_files.txt`), and the subset on tilted panoramas for the counterfactual (`labels_levelled.csv`).
2. **Stage** (klone, `analysis/ai_labels_stage.slurm`, the read-only rrsync key, one connection for the single
   965-file batch, no retry): **all 965 panoramas were in the lab store** (`stage_missing.txt` empty, 1.9 GB).
3. **Crops as served** (`analysis/ai_labels_eval.py crops`, the October pipeline unchanged): `read_store_panorama`
   (decode, 2:1 check, resize to 8192×4096) → `create_perspective_crop` with no tilt (a non-GSV human label is rendered
   in the rig frame, as sidewalk-ai-api renders `coord_frame=rig` with no pose) → Depth Anything V2 ViT-B depth-sized
   crop → q95 WebP, i.e. the stack `docs/serving-parity-2026-10.md` measured against the API.
4. **Levelled counterfactual** (`crops --level-with-pose`, new): for each label on a panorama with |SfM pitch| or
   |roll| > 2°, the same rig pixel is re-rendered **levelled** with the stored SfM pose. The pose is converted to the
   geometry package's sign as `crop_pose.pose_for_row` does for Mapillary (stored pitch is positive nose-up, so
   (−pitch, +roll)); `crop_pose.rig_to_level_norm` finds the level-frame point whose ray the full tilt (β 1) maps onto
   the rig pixel, so the levelled view is centred on exactly the pixel the labeller clicked
   (`tests/test_mapillary_shadow.py` checks the round trip). This asks whether serving with no levelling costs accuracy.
5. **Score** (`mapillary_shadow.py score`): each type's round-3 best checkpoint (`training_run.json`
   `best_model_checkpoint`), whose `model.safetensors` sha256 equals the LFS object at the revision sidewalk-ai-api
   pins (checked for all five, table under Provenance).
6. **Served vote** (`report`): the verdict is the argmax; its confidence goes through the **served accuracy map** for
   the type (sidewalk-ai-api `accuracy_mappings/<type>.json` at `origin/main` 21a00c5, API 1.2.2; each file's sha256
   equals `MODEL_MAP`'s `accuracy_map_sha256`), looked up as `main.py` does (the largest threshold ≤ confidence, 0
   below the first). **The API has one map per type and no per-city map**: the `city` field only locates the
   panorama in the store, so a city outside the training deployments gets the same map as every other city; there is
   no fallback to find. The vote is Agree when that accuracy is ≥ the city's `ai-validation-min-accuracy`
   (SidewalkWebpage `conf/cityparams.conf` on `develop` 1a1df4a45: **0.92 for all four cities**), else Unsure
   (`AiService`: `if (validationAccuracy >= AI_VALIDATION_MIN_ACCURACY) validationResult else Unsure`). The shipped
   maps cap every Disagree at 0.9199 or below, so the AI can only vote Agree or Unsure.
7. **Analysis** per type (pooled over cities, as the cells are tiny) and per city: base rate (share of referenced
   labels the humans called correct; an always-Agree rule has this precision), AI Agree rate, Agree precision with a
   Wilson 95% interval, precision lift over the base rate, false-Agree count, AUC with a panorama bootstrap (≥ 5 labels
   per class), the AI Agree rate on Unsure-dominant and tied labels, voted vs unvoted score distributions, every metric
   by flag, levelled-vs-served deltas, and a threshold sweep 0.90–0.99.

**Flags.** `nadir`: rig elevation below −49° (the camera vehicle or roof rack); `far`: shallower than 5.625° below
the horizon; `placeholder_pose`: SfM pitch and roll both within 0.05° of 0; `tilt_gt2`: |pitch| or |roll| > 2°;
`size_mismatch`: the store file's decoded size differs from the recorded `pano_width × pano_height` (the truncated
13312×6656 files of [#144](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/144) are one case).
This run predates #144's check, now on master: `crops` refuses a cut-off or padded file, so a rerun would leave such a
label unscored and count it as `failure`. There is none here, so no result changes.
Elevation is the rig-frame one, what the image shows; `per_label.csv` also carries the gravity-frame elevation.

**Evidence classes, not a gate.** A Wilson lower-bound non-inferiority test needs 35 correct Agrees with none wrong to
put the lower bound at 0.90 (45 for 0.92). Only CurbRamp has that many referenced Agrees (52), and one false one leaves
its bound at 0.899; the other four types have too few for any result to pass. Each type is therefore
classed `failure` (Wilson **upper** bound on Agree precision < 0.90, or ≥ 2 false Agrees inside one flag with Agree
precision there < 0.80), `supported` (Wilson lower bound ≥ 0.90), or `underpowered` (no evidence of failure).

**The Wilson intervals are somewhat narrow**, here and in the packet: they count every label as independent, but labels
share panoramas (2,546 on 965) and the people who placed them. The AUC interval does resample whole panoramas.

## Results

Every table below is generated in [`mapillary-shadow-2026-12/tables.md`](mapillary-shadow-2026-12/tables.md); the
summaries here quote it.

### Store coverage and panorama facts

| city | panos | missing from store | undecodable | decoded size ≠ recorded | placeholder-level pose | \|pitch\| or \|roll\| > 2° |
|---|---:|---:|---:|---:|---:|---:|
| juneau-ak | 16 | 0 | 0 | 0 | 0 | 7 |
| laurens-ia | 737 | 0 | 0 | 0 | 4 | 585 |
| richmond-va | 212 | 0 | 0 | 0 | 4 | 164 |

- **No label would fail for want of a panorama today.** The staging rsync found all 965 files, every file decoded at its
  recorded size, and no truncated 13312×6656 file exists among them
  ([#144](https://github.com/ProjectSidewalk/sidewalk-validator-ai/issues/144) does not touch these panoramas). That is
  the store on 2026-12-17. A label placed later on a panorama the scraper has not fetched still gets a permanent
  `label_ai_failure` under #6213, so the PR's store-coverage checkbox stays relevant for new imagery.
- **Most Mapillary panoramas are tilted:** 78% have |SfM pitch| or |roll| above 2°. In Richmond the p95 |pitch| is 15.5°.
  Placeholder-level poses (pitch and roll both about 0) are rare: 8 panoramas.

### The votes the AI would cast

| type | labels | Agree | Unsure | Agree rate | Agree rate by city |
|---|---:|---:|---:|---:|---|
| CurbRamp | 931 | 616 | 315 | 66% | Richmond 88%, Laurens 59%, Juneau 86% |
| NoCurbRamp | 201 | 2 | 199 | 1% | Laurens 0%, Richmond 15% |
| Obstacle | 68 | 8 | 60 | 12% | Laurens 13%, Richmond 5%, Juneau 1 of 2 |
| SurfaceProblem | 1,176 | 751 | 425 | 64% | Laurens 68%, Richmond 29% |
| Crosswalk | 170 | 129 | 41 | 76% | Richmond 91%, Laurens 10%, Juneau 75% |

All 2,546 labels were cropped and scored, and the AI cast no Disagree. NoCurbRamp and Obstacle almost never vote,
because their maps clear 0.92 only at confidence 0.9999 and 1.0. The city split is large for Crosswalk (Laurens 10%,
Richmond 91%) and SurfaceProblem (Laurens 68%, Richmond 29%). That fits a rig or deployment effect and has not been
diagnosed; the voted Laurens Crosswalks (4) are too few to say which side is wrong.

### Against the human majority

| type | referenced | base rate | AI Agree | false Agree | Agree precision [Wilson 95%] | lift | AUC [95% pano CI] | class |
|---|---:|---:|---:|---:|---|---:|---|---|
| CurbRamp | 76 | 95% | 52 | 1 | 0.981 [0.899, 0.997] | +0.033 | — (4 rejected) | underpowered |
| NoCurbRamp | 42 | 81% | 0 | 0 | — | — | 0.908 [0.780, 0.992] | underpowered |
| Obstacle | 8 | 75% | 0 | 0 | — | — | — | underpowered |
| SurfaceProblem | 39 | 97% | 26 | 0 | 1.000 [0.871, 1.000] | +0.026 | — (1 rejected) | underpowered |
| Crosswalk | 37 | 95% | 31 | 1 | 0.968 [0.838, 0.994] | +0.022 | — (2 rejected) | underpowered |

- **No failure.** No Wilson upper bound falls below 0.90. The two false Agrees (one CurbRamp in Laurens, one
  Crosswalk in Richmond) carry no flag.
- **Nothing is certified either.** CurbRamp's lower bound misses 0.90 by 0.001. The lift over an always-Agree rule is
  2–3 points, so the precision mostly reflects how good the humans' labels already are.
- **NoCurbRamp ranks well and votes almost never.** Its AUC is 0.91 on 42 labels with 8 rejections, close to GSV's
  unseen-deployment 0.88. At the served gate it casts 2 Agrees in 201 labels, so it will barely act.
- **Unsettled labels.** On the 12 Unsure-dominant labels (8 NoCurbRamp), the AI votes Agree on none.

GSV round 3 for comparison ([`retrain-2026-10.md`](retrain-2026-10.md); unseen-deployment Agree precision under each
deployment's own mix): CurbRamp 0.994 at 75% coverage, NoCurbRamp 0.935 / 37%, Obstacle 0.931 / 49%,
SurfaceProblem 0.883 / 53%, Crosswalk 0.994 / 86%. The Mapillary Agree rates on referenced labels (68%, 0%, 0%,
67%, 84%) are in the same range for CurbRamp, SurfaceProblem and Crosswalk. The precisions match or beat the GSV
numbers, but at a 95–97% base rate that comparison means little.

### Selection bias, flags, levelling, thresholds

- **Voted vs unvoted.** The AI's Agree rate on voted and unvoted labels is close for every type: CurbRamp 68% vs 66%,
  SurfaceProblem 67% vs 64%, Crosswalk 84% vs 74%. The flag rates are similar too. The unvoted SurfaceProblem and
  Crosswalk labels have a fatter low-score tail (p10 of p(correct) 0.45 vs 0.81, and 0.001 vs 0.96), so the voted
  labels look somewhat easier than the rest. The masked packet's unvoted sample is the check on that.
- **Flags.** `nadir` covers 5 labels, none of them referenced, and `far` 53, one of them referenced (the Crosswalk
  `richmond-va:38533`, where the AI and the human both say Agree), so neither flag can be scored. The
  AI's Agree rate on far labels is close to the rest (CurbRamp 87%, SurfaceProblem 47%). Nadir labels get Agree on 1
  of 5. A force-Unsure-on-nadir pre-filter would touch 5 labels, so it is cheap and buys little. `size_mismatch` is
  empty. `placeholder_pose` covers 29 labels, 3 of them referenced (all Agree, all right). Neither
  false Agree carries `tilt_gt2`, but both panoramas are tilted by a little over 2° in all (`laurens-ia:2780`
  2.3°, `richmond-va:25195` 2.2°): the flag tests pitch and roll separately, and each is under 2°. So neither label is in
  the levelled comparison below, and levelling was not tested on them.
- **Levelled counterfactual** (1,912 labels on tilted panoramas). Levelling flips the vote on 113 labels, 6%: 57 from
  Agree to not and 56 the other way. The mean Δ p(correct) is within ±0.01 for CurbRamp, SurfaceProblem and Crosswalk,
  −0.013 for NoCurbRamp and −0.044 for Obstacle. On referenced labels, Agree precision is unchanged for SurfaceProblem
  (25/25 → 24/24) and Crosswalk (18/18 → 20/20). For CurbRamp it gets slightly worse (39/39 → 35/36): levelling turns
  one human-rejected label into an Agree. **Levelling does not improve accuracy, so serving rig-frame and untilted,
  as #6213 does, costs nothing measurable.**
- **Threshold sweep.** Raising the gate to 0.93 trims CurbRamp Agrees from 66% to 54% of labels and removes its one
  false Agree. For SurfaceProblem it halves the Agrees (64% → 32%). The single false Crosswalk Agree survives up to
  0.96. With one or two errors per type, the sweep does not support a different threshold.

## Masked packet, rated 2026-12-22

One project lead rated all 137 items without the AI's votes (11 active minutes by the page's own timer; the per-item
times add up to 10.4, median 1.3 s; no Can't tell).
Every table, with severity, tag and city slices, is in [`packet.md`](mapillary-shadow-2026-12/packet.md); per item in
[`packet_ratings.csv`](mapillary-shadow-2026-12/packet_ratings.csv).

| Type | AI Agree: right (Wilson 95%) | AI Unsure: label correct | All: label correct |
|---|---|---|---|
| CurbRamp | 26/26 (0.871-1.000) | 7/10 | 33/36 |
| Crosswalk | 26/26 (0.871-1.000) | 10/10 | 36/36 |
| SurfaceProblem | 24/25 (0.805-0.993) | 10/10 | 34/35 |
| Obstacle | 8/8 (0.676-1.000) | 7/10 | 15/18 |
| NoCurbRamp | 2/2 (0.342-1.000) | 9/10 | 11/12 |

- **No type is held** under the rule below (2 or more wrong in a type's 25 sampled Agrees). The one wrong Agree is a
  SurfaceProblem, `richmond-va:34776`: grass beside the path that does not impede it. The 26 Agrees of CurbRamp and of
  Crosswalk are the 25 sampled ones plus that type's one conflict, which was picked and not sampled. The rule applies to
  the 25: 25/25 (0.867-1.000) for each.
- **The rater sided with the AI on both conflicts, one of them about the rater's own label.** The rater had placed
  `laurens-ia:2780` (CurbRamp); another lead had placed `richmond-va:25195` (Crosswalk). Each had one human Disagree,
  from someone who is not a lead. So the first is no independent support for the AI.
- **Seven of the eight labels called incorrect were ones the AI left Unsure.** It also left 43 correct ones Unsure. These
  are counts within the packet, not rates for all labels: the groups were sampled at very different rates (for example
  25 of 725 unvoted SurfaceProblem Agrees, but 10 of 52 unvoted Obstacle Unsures).
- **The rater is not independent of the labels.** The rater placed 93 of the 137, and called 91 of those correct. On
  labels placed by people who are not leads, the AI's Agrees were right 22 of 22 times (0.851-1.000): 13 Crosswalk, 8
  CurbRamp, 1 Obstacle, no SurfaceProblem.
- **SurfaceProblem is the least tested.** All 35 items were placed by leads, 31 by the rater. Of the 25 Agrees, 23 were
  on the rater's labels (22 called correct) and 2 on another lead's (both called correct). The AI's 751 Agrees on
  this type look the same: 629 are on the rater's labels, 103 on another lead's, 19 on anyone else's. So the packet
  covers what would be voted on today, and says nothing about SurfaceProblems from the public.
- Nearly every label is correct, so these precisions cannot be told apart from always voting Agree. The slices
  are too thin to read by severity or tag, and training counts per slice are not added here.

## Recommendation for SidewalkWebpage#6213

**Updated 2026-12-22, after the packet.** CurbRamp, Crosswalk, NoCurbRamp and Obstacle: merge, as below.

**SurfaceProblem passes the hold rule, but that is weak evidence that its Agrees are good enough:**

- **Almost no independent check.** Of its 25 sampled Agrees, 23 are on labels the rater had placed and 2 on another
  lead's. None is on a label from the public.
- **The rule is easy to pass.** At most 1 wrong in 25 happens 27% of the time when the true precision is only 0.90, and
  39% of the time when it is 0.92.
- **The result does not show the 0.92 the gate asks for.** 24 of 25 has a 95% lower bound of 0.805.
- **What it means for the votes.** If 1 in 25 held across the 751 Agrees, about 30 would be wrong. The interval allows
  from about 5 to about 147.

**Decision (the repo owner's, 2026-12-22):** turn SurfaceProblem on for Mapillary with the other types anyway, in
SidewalkWebpage#6213 (not yet merged). The reason is that nearly all current ones are on leads' labels: 732 of the 751
Agrees, against 19 on anyone else's. The packet does not prove that this is safe. Check the type again once the public has
placed enough SurfaceProblems on Mapillary to sample.

The table and points below are as written before the rating.

| type | evidence on Mapillary | recommendation |
|---|---|---|
| CurbRamp | 52 Agrees, 1 wrong; no failure; levelling irrelevant; GSV record strong | **merge** |
| Crosswalk | 31 Agrees, 1 wrong; no failure; Laurens votes rarely (10%), Richmond 91% | **merge** |
| NoCurbRamp | AUC 0.91, but 2 Agrees in 201 labels | **merge** (the AI barely votes: low risk, low value) |
| Obstacle | 8 referenced, 0 Agree; 8 Agrees in 68 labels | **merge** (the AI barely votes) |
| SurfaceProblem | 26/26 Agrees right, but base rate 97% (38 vs 1), reference 81% lead votes; ~750 Agree votes would land; GSV unseen AUC 0.71, Agree precision 0.883 | **decide before merging**: either accept, which matches GSV where it already votes, or restrict SurfaceProblem for Mapillary until the masked packet is rated |

1. **Merge as is is defensible.** No type shows evidence of failure. Store coverage is complete. Rig-frame serving
   with no pose is as good as levelling. The AI never votes Agree on labels the humans left unsettled.
2. **It is not proof.** The reference holds 17 rejections in total, nearly all one-vote, and most labels are
   lead-placed. The honest reading is "no evidence of failure, underpowered" for every type.
3. **The cheapest extra check is the masked packet:** 137 items. It shows both conflicts, 25 AI-Agree and 10
   AI-Unsure unvoted labels per type (fewer where the pool is smaller), in
   `~/Data/mapillary-shadow-2026-12/packet-2026-12-22/`, not in the repo, since it holds street imagery. The key to
   open after rating is beside that folder (`packet-2026-12-22_key.csv`). If it shows 2 or more
   wrong Agrees in a type's 25-item AI-Agree sample, hold that type for Mapillary. Doing so needs a per-type filter
   that #6213 does not have today.
4. **No pre-filter is needed:** nadir affects 5 labels, placeholder poses 29, and levelling changes nothing.
5. **Keep the store-coverage checkbox** for imagery added after 2026-12-17. Note too that Juneau's 53 labels, on which
   the AI would cast 43 Agrees, have no human reference at all.

## Limits

- **Reference size and source.** There are 17 human rejections in total, 197 of 202 references are one vote, and the
  leads placed most labels and cast up to 81% of the votes (SurfaceProblem). This is lead-on-own-deployment judgement,
  not crowd consensus.
- **Selection.** Voted labels came through the validation queue. The voted-vs-unvoted comparison finds similar AI
  Agree rates, but the unvoted SurfaceProblem and Crosswalk labels have more low-scored items.
- **Served-stack parity is by construction, not by calling the API.** The crops come from training's code, which
  `serving-parity-2026-10.md` matched to sidewalk-ai-api on GSV. This run did not call the deployed API.
- **AUCs** exist only for NoCurbRamp. The others have fewer than 5 rejections.
- **The per-city threshold is 0.92 everywhere**, read from `develop`. A deployment's server config could differ.
- Not done (cut by design): jitter and roll perturbation, embedding OOD distance, image-based tilt estimates,
  retraining.

## Provenance

- Code: branch `mapillary-shadow-scoring`. Crops and scores were made at e355d72 (the commit the klone job logs). The
  report and packet code came later on the branch and do not touch crops or scores.
- rawLabels pulls (2026-12-17 UTC, `fetch_all.py --cities`), sha256: richmond-va
  `da429ce3ff56d844ecc7e26235a5af9fca4dd54ce4e465f82fea7352e83ead6a`; laurens-ia `a6f8387a0941d6eab433ed5b427aaeda9b8c7ce8f72a0eb750bdd8f5d2df36c7`; juneau-ak
  `ccf20ad0cd5170c8decff266f9433eaa4e840835257f53f67a8bdf1d349c77b8`; evansdale-ia
  `5e16e921e5324215fd7c00cb808188e9a14102dc1590f7592065fed49c8ec3c4`.
- `labels.csv` `a0741624b6d4963942c956e8e451fe31dba8ab99ace221c45ef252f965acd672` (2,546 labels);
  `labels_levelled.csv` `61ab336a66433e069c66de0b0aacbc02fe7f8bba450aa12981abd51c6a28a11c` (1,912);
  `stage_files.txt` `bf38bad40aa7fc712721556544034709f5c7c6552dd1022b4e6ec05023b5b603` (965 panoramas, 0 missing).
- klone jobs: **44276432** (stage, one rsync batch, rc 0, 1.9 GB) and **44276433** (L40; served crops, levelled crops,
  scoring; COMPLETED in 1:16:32). Crops: sidewalk-panorama-tools
  `7ce25ffbddae23d85f9976ec0a925707a0d64a89`, Depth Anything V2 ViT-B, all 2,546 + 1,912 `ok`. `manifest.csv`
  `b1c6ac264f22e4062fb96872713a1fd678565eb8fc760117b153a5b298a2a6b9`; `levelled/manifest.csv`
  `949ed0e5f0ed7c5a680112e9ea0be2284e9e68b320bb8dd62d9c4e11fa32c491`; `predictions.csv`
  `4503ef1cd1fdd436f6f021e66253b9ad844d5d99bf277ed191f31cad7f00dff7`; `levelled/predictions.csv`
  `95b84b1003136e1aa40201dd067dbfd2d59ab6a149335e779e4383f915f428ff`.
- Checkpoints (round 3, `retrain-2026-10/<Type>/dinov2/<best>`), where `model.safetensors` sha256 equals the Hugging Face
  LFS object at the revision sidewalk-ai-api pins:

  | type | checkpoint | HF revision | model.safetensors sha256 |
  |---|---|---|---|
  | CurbRamp | checkpoint-4340 | 6791a64185caa5e99c8b65a9bd5f05a73961d919 | e5f146e96a7735ecbc7b39776a932bd09690b22efa3ce0917c2d7e3a8e9dc317 |
  | NoCurbRamp | checkpoint-3438 | ca7167d9ae145e10db9eaef64b425f2abad40d8a | e8d765cad6c9f7cf9609353a8199cc1c048ecf09f01a81c95bbf1a1961e491a2 |
  | Obstacle | checkpoint-6930 | 64b082c06cb7bef1943e35d707381e777793ad98 | 7344c1dd51b81a797f059fc300941dba814ea1bd54429cd90fba9a4252103506 |
  | SurfaceProblem | checkpoint-5593 | b5497b7111e5216b97697fda410d3f62d933a748 | dc9e415ba60c2c6cda6eab1030af0c9f0bec6e331f11c1cfd412b7881579a53f |
  | Crosswalk | checkpoint-528 | b8498b82ebeb6a4b69bfa1c2a1193a868fc97810 | 24a2e8d6a0753d35fdf80d6bb2be0f2d3e8630169766d91790bb6cf15ab34f66 |

- Accuracy maps: sidewalk-ai-api `origin/main` 21a00c5 (API 1.2.2), `accuracy_mappings/<type>.json`. Each sha256
  equals `MODEL_MAP.accuracy_map_sha256`: crosswalk `8375e72e…`, curbramp `e097f568…`, nocurbramp `8dc1f830…`,
  obstacle `b76b567a…`, surfaceproblem `fa4eeec2…`. Thresholds: SidewalkWebpage `develop` 1a1df4a45,
  `ai-validation-min-accuracy` 0.92 for all four cities.
- Bootstrap: 1,000 panorama resamples, seed 20261216. Packet: seed 20261216, key
  `0d48fc0ac918308bce2ba956691fcc308c10abf822219efada6b7ac5a1b05e69`.

- Packet rating: export `mapillary_shadow_2026_12__<rater>__2026-12-22_0954.json`, sha256
  `6b345dc3b72824a280b3bab975228327a013723b234722b1c27ad36c763cbb69`, in `~/Data/mapillary-shadow-2026-12/ratings/`
  (outside the repo). The page's Mapillary links were re-aimed at the label after 77 items; nothing else changed.
  Rubric `v2`, sha256 `6d5baa1041bcb511ea2cccf4813a2e8d365287879d0ce20d5cbc8ad5f2ba4a7d` (the export's
  `rubric.sha256`, over the wording the rater saw). `packet-score` stops on an export with another rubric version or key.

## Reproduce

```
python analysis/fetch_all.py RUN/rawlabels --cities richmond-va,laurens-ia,juneau-ak,evansdale-ia
STAFF="<name>=<user_id>,<name>=<user_id>" python analysis/mapillary_shadow.py select --rawlabels RUN/rawlabels --out RUN
# klone, from a checkout of this branch with the Depth-Anything-V2 submodule and the ViT-B depth checkpoint:
RUN=/gscratch/makelab/jfroehli/mapillary-shadow-2026-12 DEST=/gscratch/makelab/jfroehli/pano-stage/mapillary-shadow \
  sbatch analysis/ai_labels_stage.slurm
RUN=/gscratch/makelab/jfroehli/mapillary-shadow-2026-12 STORE=/gscratch/makelab/jfroehli/pano-stage/mapillary-shadow \
  sbatch analysis/mapillary_shadow.slurm
# Mac, with sidewalk-ai-api's accuracy_mappings/ at the commit above:
python analysis/mapillary_shadow.py report --run RUN --maps MAPS \
  --min-accuracy richmond-va=0.92,laurens-ia=0.92,juneau-ak=0.92,evansdale-ia=0.92 --out docs/mapillary-shadow-2026-12
# masked review packet (street imagery: outside the repo; needs sidewalk-panorama-tools >= 1.5.0, see below)
python analysis/mapillary_shadow.py packet --run RUN --crops RUN/crops --maps MAPS \
  --min-accuracy richmond-va=0.92,laurens-ia=0.92,juneau-ak=0.92,evansdale-ia=0.92 --rater RATER \
  --out ~/Data/mapillary-shadow-2026-12/packet-2026-12-22
```

Score a rated packet (same environment as the page; `RATER_ID` tells the rater's own labels apart and is never written):

```
RATER_ID=<user_id> python analysis/mapillary_shadow.py packet-score --export EXPORT.json \
  --key ~/Data/mapillary-shadow-2026-12/packet-2026-12-22_key.csv --run RUN --out docs/mapillary-shadow-2026-12
```

**The packet page** was rebuilt on 2026-12-22 on sidewalk-panorama-tools' shared review sheet (v1.5.0, issue #147), which
times the review and exports the rubric's wording and hash. The 137 items, their order, the ringed images and the key
are byte for byte those of the 2026-12-16 page, which was never rated and should not be. The question now says to judge
the ringed spot as when labeling in Project Sidewalk. The export is JSON: `verdicts` maps `item_id` to `correct`,
`incorrect` or `cant_tell`, to join to the key on `item_id`; `meta.key_sha256` names the key. This repo pins an older
sidewalk-panorama-tools for training, so build the packet in an environment of its own:
`pip install "pandas<3" numpy pillow "sidewalk-panorama-tools @ git+https://github.com/ProjectSidewalk/sidewalk-panorama-tools@v1.5.0"`.

Unit tests: `pytest -q tests/test_mapillary_shadow.py tests/test_ai_labels_eval.py`.
