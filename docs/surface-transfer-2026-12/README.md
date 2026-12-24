# Why the SurfaceProblem validator drops on unseen deployments (December 2026)

The round-3 validator scores AUC 0.896 on familiar deployments (test, n 2,255) and 0.711 on three unseen ones
(n 847): tucson-az, private city A (outside the US) and private city B (US). Is the crowd wrong there, or the model?

**Short answer.** Both, in different places, and there is no trustworthy single split. The drop is concentrated in
city A, mostly labels tagged brick/cobblestone, where a few validators reject what the labelling guide says to label,
and where the training targets have the same fault. Outside city A and off brick a smaller gap remains, about 0.07.
There the few expert votes we have mostly point at the model, except in tucson-az, where they are split.

## 1. Where the drop is (volunteer targets, all rows)

Within-city AUC averages per-deployment AUCs, weighted by the number of incorrect-correct pairs. Intervals resample
labels within a deployment.

| Rows | Familiar n | Familiar | Unseen n | Unseen | Gap |
|---|---:|---:|---:|---:|---:|
| All, pooled | 2,255 | 0.896 | 847 | 0.711 | 0.185 |
| All, within-city | 2,255 | 0.857 [0.835, 0.877] | 847 | 0.682 [0.639, 0.721] | 0.175 |
| Without brick | 2,178 | 0.860 [0.836, 0.882] | 559 | 0.784 [0.739, 0.826] | 0.076 |
| Without city A | 2,255 | 0.857 | 491 | 0.778 [0.726, 0.825] | 0.079 |
| Without either | 2,178 | 0.860 | 472 | 0.792 [0.742, 0.835] | 0.068 |
| Brick only | 77 | 0.908 [0.667, 1.000] | 288 | 0.575 [0.499, 0.645] | |

| Unseen deployment | n | AUC | brick AUC (n) | non-brick AUC (n) |
|---|---:|---:|---:|---:|
| city A | 356 | 0.612 | 0.575 (269) | 0.694 (87) |
| city B | 262 | 0.798 | (1) | 0.806 (261) |
| tucson-az | 229 | 0.743 | 0.24 (18) | 0.765 (211) |

- **Brick and city A cannot be separated**: 269 of the 288 unseen brick rows are city A's.
- **It is not label mix.** Reweighting the familiar rows to the unseen mix of brick, first tag, severity, vote margin
  or number of voters moves 0.896 by at most 0.02.
- **It is not "outside the US".** Familiar deployments outside the US score 0.913 within-city (n 839), US ones 0.841 (n 1,416).
- **Severity:** unseen is lowest at severity 1 (0.650 within-city, n 574) and best at 3 (0.822, n 74).
- **More votes help only at home.** With 3 votes the within-city AUC is 0.884 familiar and 0.640 unseen.
- **The unseen verdicts come from very few people.** One validator voted on all 214 of city A's incorrect rows and one
  on 184 of tucson-az's 185; for city B the top share is 71%, for familiar rows 12%.
- It holds for the five `baseline-rerun` seeds: unseen pooled 0.695-0.721, unseen non-brick within-city 0.742-0.783.

## 2. Brick: the crowd contradicts the guide, and training teaches it

- Experts agreed with 617 of 658 brick labels they voted on (94%; 87% of the others).
- City A's two busiest validators agree with 42% and 51% of brick labels, four others with 98-100%.
- Training has 242 `incorrect` and 95 `correct` brick rows, and one familiar deployment (amsterdam) supplies 182 of the 242.
- Of volunteer-rejected training rows that also have an expert vote, the expert agreed with the label on **57 of 68**
  brick rows, against 24 of 402 others. So the bad targets we can see are a brick problem, not a general one.
- The model rejects 33 of the 51 brick test labels an expert called valid (65%; 49-73% across the five other runs), against 12%
  of familiar and 21% of unseen non-brick ones.

## 3. Who is wrong, by the experts' own votes

Rows whose target came from the vote margin, that also have an expert vote. This is **not a random sample**, and the
expert's vote is one of the votes in the margin, which favours the crowd (it almost rules out "crowd correct, expert
says invalid").

| | rows with an expert vote | crowd and model disagree | expert sides with the crowd (model wrong) |
|---|---:|---:|---:|
| Unseen | 80 | 32 | 24 (75% [58, 87]) |
| Familiar | 342 | 40 | 37 (93% [80, 97]) |

| Crowd says incorrect | expert says the label is valid |
|---|---:|
| Unseen | 14/28 (50% [33, 67]) |
| tucson-az | 12/22 (55% [35, 73]) |
| Familiar | 15/101 (15% [9, 23]) |

So a crowd rejection is far less reliable on the unseen deployments, and the crowd's approvals hold up. Even so,
scoring against experts instead of the crowd does not lift the unseen AUC: 0.706 [0.555, 0.849] against 0.704 on
the same 170 rows. That interval is too wide to rule out a lift.

## 4. The blind read did not pass its gate

**These are a model's opinions (claude-opus-5-6), never ground truth and never training data.** It read 377 crops
blind, under [`rubric.md`](rubric.md), which was frozen first. The bar set beforehand was 70% agreement with experts.

| Reliability | result (model opinion) |
|---|---|
| Same verdict on a repeated crop | 28/28; 25/25 when more than 20 cards apart |
| Agreement with experts, guide reading | **44/64 = 69% [57, 79]: below the bar** |
| Agreement with experts, functional reading | 36/64 = 56% [44, 68] |
| Crowd's agreement with experts on the same 64 cards | 33/64 = 52% |

It is consistent but not reliable enough, so **its split is not used as evidence**. The cards were
chosen to be contested, so 69% is not a rate for ordinary labels. For the record only:

| Unseen rows where crowd and model disagree (model opinion, unusable) | n | crowd wrong | model wrong | ambiguous |
|---|---:|---:|---:|---:|
| Guide reading, weighted | 107 | 35% [27, 44] | 64% [55, 72] | 0.6% |
| of these, crowd says incorrect | 60 | 49% [36, 64] | 50% [36, 63] | 1% |
| of these, crowd says correct | 47 | 21% [12, 33] | 79% [67, 88] | 0% |

| AUC on the same cards (model opinion, unusable) | unseen | familiar | gap |
|---|---:|---:|---:|
| Crowd as reference | 0.681 [0.610, 0.750] | 0.907 [0.871, 0.939] | 0.226 [0.143, 0.304] |
| Reader, can't-tell dropped | 0.621 [0.520, 0.725] | 0.772 [0.617, 0.909] | 0.151 [-0.033, 0.317] |
| Reader, can't-tell takes the crowd's verdict | 0.626 [0.527, 0.727] | 0.772 | |
| Reader, can't-tell counted against the model | 0.606 [0.506, 0.707] | 0.772 | |

Share of the gap that goes away: 33% [-55, 115], which is no information. The gap narrows only because the familiar
AUC falls. The unseen AUC does not rise.

**Limits of the read.** Only 2 of 377 cards were called can't-tell, but 48% were marked low confidence, so "ambiguous"
is understated. The reader knew the aggregate findings of section 1 beforehand. Six readings in one batch were first
saved wrongly and restored to the recorded judgments before unblinding. The familiar AUC is pooled over about 30
deployments (64 cards), not within-city. The analysis used 2,000 bootstrap draws, not 4,000.

## 5. Next experiment

[`brick_prereg.md`](brick_prereg.md): retrain without the volunteer-rejected brick rows, against a matched control. It
tests the mechanism and is not a shipping candidate. Correction to that file and to the debate brief: there are four
expert-rejected brick test rows, not three.

### Result (2026-12-24): FAIL, by the registered rule

All six runs finished. Mean over seeds 42, 43, 44, with each run's threshold set as registered. Intervals resample the
51 labels (not registered, descriptive) and leave out training-seed noise.

| Share of the 51 expert-valid brick test labels rejected | seed 42 | 43 | 44 | mean |
|---|---:|---:|---:|---:|
| baseline | 32 | 28 | 28 | 57.5% |
| control (same number of other rejected rows removed) | 32 | 28 | 35 | 62.1% |
| drop (volunteer-rejected brick rows removed) | 20 | 22 | 24 | 43.1% |

| Condition | result | bar | |
|---|---|---|---|
| 1. drop - baseline | -0.144 [-0.229, -0.065], negative on all 3 seeds | -0.20 or lower | **fails** |
| 2. drop - control | -0.190 [-0.281, -0.105] | -0.15 or lower | passes |
| 3. non-brick within-city AUC change | familiar -0.002, unseen -0.009 | no worse than -0.01 | passes, narrowly |

- The targets explain **part** of it: rejection fell on every seed and by more than the control. But the cleaned model
  still rejects 43% of valid brick, so removing the tagged rows is not a sufficient fix.
- **The headline does not move.** Unseen AUC against the volunteers: 0.717 baseline, 0.718 drop, 0.722 control
  (within-city 0.694, 0.673, 0.700). Against experts, n 170: 0.734, 0.753, 0.707, with wide intervals.
- The 18 unseen labels alone: 54%, 37% (drop), 69% (control). Outside amsterdam (41 labels): 47%, 36%, 53%.
- Of the 4 expert-rejected brick rows, drop still rejects 2, 3 and 2; baseline 2, 3 and 3. Too few to judge.
- Not tested: whether untagged brick in training, or a real visual shift, keeps the rest of the rejection.
