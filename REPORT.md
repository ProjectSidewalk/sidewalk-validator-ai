# Validators in cities they have never seen
STATUS 2026-12-24 13:20: done. Branch `validator-generalization`, local only. Development cities only; six cities stay sealed and unread.

**Short version.** Validators lose accuracy in cities they never saw, mostly SurfaceProblem and Obstacle, and more outside the US. None of five fixes met our
bar. The AI's Agree votes at the 0.92 bar still measure 0.95 or better in unseen cities for every type, so no type needs to be switched off in a new city.

## Headroom (first question): no more labels are available to add
- 40 to 45 deployments per type are already in training. 97% (CurbRamp) to 100% of the usable Disagree labels in all 54 deployments are used.
- A fresh pull of the 49 public cities (Dec 24) adds 663 usable Disagree labels in ten weeks, and no new city of any size.
- So the scaling curve was skipped. Whether more cities would help was not tested.

## Familiar against unseen (same labels, scored by a model that saw the city and by one that did not)
City-mean AUC; reference = expert vote where there is one, else the training verdict; 95% intervals over cities, then panorama groups.

| type | familiar | unseen | drop | drop, 3+ votes | cities | labels |
|---|---|---|---|---|---|---|
| CurbRamp | 0.929 [0.903, 0.954] | 0.906 [0.869, 0.938] | 0.023 [0.003, 0.048] | 0.050 [0.017, 0.090] | 17 | 8,122 |
| NoCurbRamp | 0.855 [0.810, 0.894] | 0.838 [0.789, 0.879] | 0.018 [0.001, 0.034] | 0.021 [0.004, 0.039] | 17 | 14,438 |
| Obstacle | 0.869 [0.838, 0.893] | 0.835 [0.797, 0.869] | 0.034 [0.008, 0.067] | 0.043 [0.004, 0.079] | 18 | 11,781 |
| SurfaceProblem | 0.852 [0.816, 0.885] | 0.797 [0.737, 0.848] | 0.055 [0.025, 0.089] | 0.080 [0.033, 0.138] | 20 | 11,997 |
| Crosswalk | 0.938 [0.896, 0.974] | 0.917 [0.854, 0.968] | 0.021 [-0.022, 0.079] | 0.045 [-0.010, 0.133] | 11 | 1,639 |

## The drop is larger outside the US for CurbRamp, Obstacle and SurfaceProblem; not established for NoCurbRamp and Crosswalk
Exploratory: this split was chosen after seeing the city table.
| type | drop, US cities | drop, other countries | difference |
|---|---|---|---|
| CurbRamp | 0.000 [-0.012, 0.012] | 0.057 [0.020, 0.100] | 0.057 [0.019, 0.102] |
| NoCurbRamp | 0.007 [-0.011, 0.020] | 0.032 [0.000, 0.062] | 0.024 [-0.010, 0.060] |
| Obstacle | 0.007 [-0.017, 0.032] | 0.077 [0.022, 0.129] | 0.067 [0.013, 0.127] |
| SurfaceProblem | 0.027 [0.004, 0.050] | 0.106 [0.046, 0.170] | 0.078 [0.014, 0.145] |
| Crosswalk | 0.006 [-0.009, 0.021] | 0.034 [-0.045, 0.134] | 0.028 [-0.052, 0.130] |

Against expert votes alone the outside-US drop stays for Obstacle (0.071 [0.020, 0.130]) and is not established for the others (4 cities each, none for Crosswalk).
Whether part of the SurfaceProblem drop is local voting habit is open.

## Fixes: no arm met the pre-registered bar
Change in city-mean AUC on unseen cities against the baseline, same labels, seed 42. The bar: +0.005 on average, more than a repeat with another seed, no type worse than -0.010.

| arm | CurbRamp | NoCurbRamp | Obstacle | SurfaceProblem | Crosswalk | mean | mean, experts only |
|---|---|---|---|---|---|---|---|
| repeat (seed 43) | +0.002 [-0.008, 0.011] | -0.010 [-0.027, 0.005] | -0.002 [-0.021, 0.015] | +0.004 [-0.011, 0.020] | -0.003 [-0.016, 0.010] | -0.002 | -0.001 |
| balanced over cities and classes | -0.004 [-0.013, 0.004] | 0.000 [-0.012, 0.013] | -0.010 [-0.028, 0.008] | +0.004 [-0.013, 0.022] | +0.003 [-0.028, 0.038] | -0.001 | -0.002 |
| one model for all five types | +0.005 [-0.007, 0.017] | +0.001 [-0.019, 0.016] | -0.004 [-0.025, 0.017] | +0.019 [-0.002, 0.041] | -0.007 [-0.043, 0.017] | +0.003 | +0.004 |
| targets anchored on expert votes | -0.012 [-0.028, -0.001] | -0.014 [-0.027, 0.000] | -0.009 [-0.025, 0.009] | -0.003 [-0.019, 0.011] | +0.004 [-0.010, 0.018] | -0.007 | -0.003 |
| DINOv3-L backbone | -0.006 [-0.019, 0.005] | -0.014 [-0.033, 0.003] | -0.004 [-0.022, 0.018] | +0.011 [-0.007, 0.029] | -0.007 [-0.027, 0.011] | -0.004 | 0.000 |

- The joint model is the only one above zero, but it loses 0.028 [0.002, 0.060] on Obstacle labels with 3 or more votes.
- Longer training (15 epochs, SurfaceProblem, two of five folds): 0.000 [-0.017, 0.019] unseen.
- The noise yardstick is one repeat, so effects of a few thousandths either way are unresolved. This does not show the arms are equivalent.

## Where local votes contradict the guide (experts as reference; experts did not vote on a random sample)
- Crowd rejects, expert accepts: SurfaceProblem 443 of 665 (67%), CurbRamp 28%, NoCurbRamp 23%, Obstacle 22%, Crosswalk 7%.
- Brick or cobblestone SurfaceProblem: 174 of 186 crowd rejections overturned, 10 cities.
- **Second case: missing ramps tagged "alternate route present": 186 of 367 (51%) overturned, 21 cities.** The site has that tag for exactly these labels.
- Weaker: Obstacle tagged vegetation (65 of 105) and narrow (44 of 79).
- The other way, crowd accepts and expert rejects: Obstacle 743 of 3,158 (24%), mainly poles and parked cars.
- It is not a few people: 366 validators cast the overturned SurfaceProblem Disagrees.

## Agree votes in a city the model never saw
Baseline model, 0.92 bar on a confidence map fitted on its own cities. Precision is reweighted to each city's own share of wrong labels. The last column is raw agreement with
existing expert votes, a harder sample.

| type | cities | precision | lowest city | labels it votes on | against experts |
|---|---|---|---|---|---|
| Crosswalk | 7 | 0.990 [0.975, 0.995] | 0.918 | 89% | 278/305, 0.911 [0.874, 0.938] |
| CurbRamp | 15 | 0.984 [0.975, 0.989] | 0.909 | 88% | 2,291/2,465, 0.929 [0.919, 0.939] |
| NoCurbRamp | 14 | 0.973 [0.912, 0.981] | 0.697 (Chicago) | 60% | 2,999/3,162, 0.948 [0.940, 0.956] |
| Obstacle | 15 | 0.975 [0.947, 0.990] | 0.938 | 30% | 1,326/1,443, 0.919 [0.904, 0.932] |
| SurfaceProblem | 16 | 0.953 [0.933, 0.982] | 0.921 | 53% | 2,523/2,717, 0.929 [0.918, 0.938] |

(Lowest city: among cities with 50 or more votes.) Weak spot: against experts, Crosswalk outside the US is 48 of 62 (0.774 [0.656, 0.860]); 13 of the 14 errors are in Amsterdam.

**Simplest rule: the 0.92 confidence bar itself, the same in every city, from day one.** Its cost is the share above that it leaves to people.
- Refitting the map to a city's own share of wrong labels, once people have voted there, lifts the lowest NoCurbRamp city from 0.697 to 0.817 and Obstacle coverage from 30% to 51%,
  at about the same precision. It needs only a count of human verdicts, no new model. It was compared on development cities only.
- A stricter bar of 0.97 costs a lot of coverage for little: Obstacle 30% to 8%, SurfaceProblem 53% to 36%, NoCurbRamp 60% to 45%.
- **These are offline numbers for a proper confidence map.** The live service differs: every live Obstacle Agree carries confidence exactly 1.0, so today no bar on the served number can act there.

## The AI's live Agree votes, and whether any should be held
Jon's decision (2026-12-24): Obstacle Agree votes stay on; narrowly missing 0.92 is no reason to hold a type or a city. An earlier draft of this
track proposed a strict hold; that proposal is withdrawn.

Votes since Oct 28, against human votes cast before the AI's, training labels removed and the rest reweighted:

| type | checked | agreement | Seattle | other cities |
|---|---|---|---|---|
| Crosswalk | 1,086 | 0.994 [0.987, 0.997] | 0.994 [0.987, 0.997] | 30 of 30 |
| CurbRamp | 3,425 | 0.975 [0.969, 0.980] | 0.975 [0.969, 0.980] | 54 of 56 |
| NoCurbRamp | 373 | 0.950 [0.916, 0.971] | 0.957 [0.923, 0.977] | 19 of 23 |
| Obstacle | 304 | 0.877 [0.826, 0.914] | 0.877 [0.822, 0.917] | 28 of 32 |
| SurfaceProblem | 578 | 0.915 [0.885, 0.939] | 0.915 [0.883, 0.939] | 23 of 25 |

Many of these checks are one person's vote. On Seattle Obstacle labels with two or more earlier voters, agreement is 0.946 [0.865, 0.980] (94 of 102), so
part of the shortfall may be single-voter error.

**No hold is proposed.** One cell with 20 or more checks is below the bar, Seattle Obstacle (0.877 [0.822, 0.917]); by Jon's decision this triggers no hold.
83 of 112 city-type cells have no clean check, so their quality is unknown. The serving track, with a different filter, measured Obstacle at 0.908 [0.880, 0.930].

Options for Jon. The floors are round numbers for illustration, not fitted, and every one of them was written down after the data were read.

| policy | cells held | votes held | correct votes lost | wrong votes avoided |
|---|---|---|---|---|
| no hold, keep reporting | 0 | 0 | 0 | 0 |
| 20+ checks and measured below 0.80 or 0.85 | 0 | 0 | 0 | 0 |
| 20+ checks and upper bound below 0.92 (Seattle Obstacle; contradicts the decision above) | 1 | 371 | 325 | 46 |
| lower bound not above 0.92, or no checks (withdrawn) | 109 | 64,137 | 61,692 | 2,445 |

Watch, too few checks to act on: Chicago Obstacle, 2 right of 4 (75 votes).

## Not verified
- The sealed read was not run (reason in the pre-registration), so nothing here is confirmed on untouched cities.
- Whether any of this holds in a new country: most countries had another city in training or have few labels.
- Fable's review of the plan ended with "keep it sealed"; Neon's two rounds ended unsigned and it has not seen the final text.
- The served models trained on almost every city, so "unseen" numbers come from the same recipe retrained, 6 epochs. It matches the served model within 0.02 AUC on shared test rows for the three types checked.
- NoSidewalk is not served and was not trained here.
