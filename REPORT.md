# Validators in cities they have never seen
STATUS 2026-12-24 10:35: baselines done, fixes training. Branch `validator-generalization`, local only. Development cities only; six cities are sealed for one final read.

## Headroom (first question): almost none
- 40 to 45 deployments per type are already in training. 97% (CurbRamp) to 100% of the usable Disagree labels in all 54 deployments are used.
- A fresh pull of the 49 public cities (Dec 24) adds 663 usable Disagree labels in ten weeks, and no new city of any size.
- So "more labels from more cities" is not a lever today, and the scaling curve was skipped.

## Familiar against unseen (same labels, scored by a model that saw the city and by one that did not)
City-mean AUC; reference = expert vote where there is one, else the training verdict; 95% intervals over cities, then panorama groups.

| type | familiar | unseen | drop | drop, 3+ votes | cities | labels |
|---|---|---|---|---|---|---|
| CurbRamp | 0.929 [0.903, 0.954] | 0.906 [0.869, 0.938] | 0.023 [0.003, 0.048] | see drop.py | 17 | 8,122 |
| NoCurbRamp | 0.855 [0.810, 0.894] | 0.838 [0.789, 0.879] | 0.018 [0.001, 0.034] | 0.021 [0.004, 0.039] | 17 | 14,438 |
| Obstacle | 0.869 [0.838, 0.893] | 0.835 [0.797, 0.869] | 0.034 [0.008, 0.067] | 0.043 [0.004, 0.079] | 18 | 11,781 |
| SurfaceProblem | 0.852 [0.816, 0.885] | 0.797 [0.737, 0.848] | 0.055 [0.025, 0.089] | 0.080 [0.033, 0.138] | 20 | 11,997 |
| Crosswalk | 0.938 [0.896, 0.974] | 0.917 [0.854, 0.968] | 0.021 [-0.022, 0.079] | 0.045 [-0.010, 0.133] | 11 | 1,639 |

## The drop is mostly outside the US (exploratory: this split was chosen after seeing the city table)
| type | drop, US cities | drop, other countries | difference |
|---|---|---|---|
| CurbRamp | 0.000 [-0.012, 0.012] | 0.057 [0.020, 0.100] | 0.057 [0.019, 0.102] |
| NoCurbRamp | 0.007 [-0.011, 0.020] | 0.032 [0.000, 0.062] | 0.024 [-0.010, 0.060] |
| Obstacle | 0.007 [-0.017, 0.032] | 0.077 [0.022, 0.129] | 0.067 [0.013, 0.127] |
| SurfaceProblem | 0.027 [0.004, 0.050] | 0.106 [0.046, 0.170] | 0.078 [0.014, 0.145] |
| Crosswalk | 0.006 [-0.009, 0.021] | 0.034 [-0.045, 0.134] | 0.028 [-0.052, 0.130] |

Against expert votes alone the outside-US drop stays for Obstacle (0.071 [0.020, 0.130]) and is not established for the others (4 cities each, none for Crosswalk).
Part of the SurfaceProblem drop is therefore local voting habit, not lost skill.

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

**No hold is proposed.** No city and type with 20 or more checks is materially below the bar (the lowest is Seattle Obstacle, 0.877). The gap is evidence, not
quality: 83 of 112 city-type cells have no clean check at all.

Options for Jon. The floors are round numbers for illustration, not fitted, and every one of them was written down after the data were read.

| policy | cells held | votes held | correct votes lost | wrong votes avoided |
|---|---|---|---|---|
| no hold, keep reporting | 0 | 0 | 0 | 0 |
| 20+ checks and measured below 0.80 or 0.85 | 0 | 0 | 0 | 0 |
| 20+ checks and upper bound below 0.92 (Seattle Obstacle; contradicts the decision above) | 1 | 371 | 325 | 46 |
| lower bound not above 0.92, or no checks (withdrawn) | 109 | 64,137 | 61,692 | 2,445 |

Watch, too few checks to act on: Chicago Obstacle, 2 right of 4 (75 votes).
