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
