339 labels, 325 decided (37 incorrect), 14 Unsure. Agreeing with every label would be right 0.875 of the time (weighted). The incorrect labels carry as much information as 16 equally weighted ones, so every AUC here rests on few rows.

Leak check: no benchmark label or panorama is in the training or validation rows of the 5 model(s).
Block faces checked for 5 model(s): 0 shared; up to 11 fitted rows per model have no face and were checked by label and panorama only.

**AUC 0.879 [0.826, 0.926]**, within-city 0.882 (4 cities), both weighted.

| Agree verdict | coverage, weighted | right / decided (Wilson 95 % lower) | precision, weighted [95 %] | wrong labels it agrees with, weighted |
|---|---|---|---|---|
| at the model's threshold (p ≥ 0.9990) | 0.40 | 196 / 199 = 0.985 (0.957) | 0.991 [0.974, 1.000] | 0.029 |
| at 40% coverage (p ≥ 0.9991) | 0.40 | 194 / 197 = 0.985 (0.956) | 0.991 [0.974, 1.000] | 0.029 |

| city | labels | decided (incorrect) | training rows | AUC, weighted | Agree coverage, weighted | right / decided (Wilson 95 % lower) |
|---|---|---|---|---|---|---|
| cdmx | 53 | 48 (9) | 27 | 0.882 | 0.15 | 29 / 29 = 1.000 (0.883) |
| chicago-il | 181 | 174 (14) | 0 | 0.882 | 0.45 | 105 / 106 = 0.991 (0.948) |
| oradell-nj | 50 | 49 (2) | 55 | n/a | 0.82 | 33 / 33 = 1.000 (0.896) |
| tucson-az | 55 | 54 (12) | 0 | 0.884 | 0.29 | 29 / 31 = 0.935 (0.793) |

| severity | labels | decided (incorrect) | training rows | AUC, weighted | Agree coverage, weighted | right / decided (Wilson 95 % lower) |
|---|---|---|---|---|---|---|
| (none) | 339 | 325 (37) | 455 | 0.879 | 0.40 | 196 / 199 = 0.985 (0.957) |

| tag | labels | decided (incorrect) | training rows | AUC, weighted | Agree coverage, weighted | right / decided (Wilson 95 % lower) |
|---|---|---|---|---|---|---|
| (none) | 76 | 74 (12) | 195 | 0.807 | 0.31 | 35 / 36 = 0.972 (0.858) |
| ends abruptly | 35 | 32 (3) | 28 | 0.641 | 0.12 | 6 / 7 = 0.857 (0.487) |
| gravel/dirt road | 25 | 24 (4) | 23 | 0.877 | 0.35 | 15 / 16 = 0.938 (0.717) |
| shared pedestrian/car space | 25 | 23 (13) | 24 | 0.867 | 0.20 | 6 / 7 = 0.857 (0.487) |
| street has a sidewalk | 48 | 45 (5) | 56 | 0.877 | 0.25 | 21 / 21 = 1.000 (0.845) |
| street has no sidewalks | 173 | 167 (4) | 167 | 0.904 | 0.57 | 129 / 129 = 1.000 (0.971) |

Training rows: mean per model, from --split; n/a without it.
