339 labels, 325 decided (37 incorrect), 14 Unsure. Agreeing with every label would be right 0.876 of the time (weighted).

**AUC 0.878 [0.825, 0.925]**, within-city 0.882 (4 cities), both weighted.

| Agree verdict | coverage, weighted | right / decided (Wilson 95 % lower) | precision, weighted | wrong labels it agrees with, weighted |
|---|---|---|---|---|
| at the model's threshold (p ≥ 0.9990) | 0.40 | 196 / 199 = 0.985 (0.957) | 0.991 | 0.030 |
| at 40% coverage (p ≥ 0.9991) | 0.40 | 194 / 197 = 0.985 (0.956) | 0.991 | 0.030 |

| city | decided (incorrect) | AUC, weighted | Agree coverage, weighted | right / decided (Wilson 95 % lower) |
|---|---|---|---|---|
| cdmx | 48 (9) | 0.880 | 0.15 | 29 / 29 = 1.000 (0.883) |
| chicago-il | 174 (14) | 0.882 | 0.45 | 105 / 106 = 0.991 (0.948) |
| oradell-nj | 49 (2) | n/a | 0.82 | 33 / 33 = 1.000 (0.896) |
| tucson-az | 54 (12) | 0.884 | 0.29 | 29 / 31 = 0.935 (0.793) |

| severity | decided (incorrect) | AUC, weighted | Agree coverage, weighted | right / decided (Wilson 95 % lower) |
|---|---|---|---|---|
| (none) | 325 (37) | 0.878 | 0.40 | 196 / 199 = 0.985 (0.957) |

| tag | decided (incorrect) | AUC, weighted | Agree coverage, weighted | right / decided (Wilson 95 % lower) |
|---|---|---|---|---|
| (none) | 74 (12) | 0.806 | 0.31 | 35 / 36 = 0.972 (0.858) |
| ends abruptly | 32 (3) | 0.643 | 0.12 | 6 / 7 = 0.857 (0.487) |
| gravel/dirt road | 24 (4) | 0.882 | 0.36 | 15 / 16 = 0.938 (0.717) |
| shared pedestrian/car space | 23 (13) | 0.867 | 0.20 | 6 / 7 = 0.857 (0.487) |
| street has a sidewalk | 45 (5) | 0.875 | 0.25 | 21 / 21 = 1.000 (0.845) |
| street has no sidewalks | 167 (4) | 0.902 | 0.57 | 129 / 129 = 1.000 (0.971) |

