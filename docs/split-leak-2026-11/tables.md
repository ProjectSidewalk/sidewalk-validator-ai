# Split leak (issue #3): results

Label-level arm seeds: 42, 43, 44. Grouped arm: stored runs, seeds 42, 43, 44. Intervals: 95% percentile bootstrap over whole merged groups (seeds held fixed for the exposure contrast, seeds resampled too for the across-arm deltas); after the semicolon, the t interval on seed-level values (Welch for the deltas). The rule needs the two to agree.

## Pre-registered reading

- Exposure contrast: **not shown (95% interval [-0.0209, +0.0209])**
- Inflation: **unresolved, upper bound +0.0094 (descriptive: runs from different dates and environments)**

## Exposure contrast (test rows of the label-level models)

| Metric | exposed - unexposed |
|---|---:|
| error at 0.5 (negative = leak) | +0.0007 [-0.0209, +0.0209]; t [-0.0265, +0.0280] |
| mean true-class probability (positive = leak) | +0.0026 [-0.0174, +0.0235]; t [-0.0252, +0.0301] |

Strata (k = 1, 2, 3+ direct companions; a stratum with fewer than 30 unexposed rows is blank and left out of the pooled number):

| Type | seed | k | exposed | unexposed | error, exposed | error, unexposed | |
|---|---:|---:|---:|---:|---:|---:|---|
| CurbRamp | 42 | 1 | 162 | 75 | 0.062 | 0.053 |  |
| CurbRamp | 42 | 2 | 70 | 5 | 0.043 | 0.200 | blank |
| CurbRamp | 42 | 3+ | 24 | 0 | 0.125 |  | blank |
| CurbRamp | 43 | 1 | 182 | 67 | 0.038 | 0.090 |  |
| CurbRamp | 43 | 2 | 58 | 10 | 0.103 | 0.000 | blank |
| CurbRamp | 43 | 3+ | 23 | 0 | 0.000 |  | blank |
| CurbRamp | 44 | 1 | 177 | 79 | 0.056 | 0.076 |  |
| CurbRamp | 44 | 2 | 60 | 3 | 0.050 | 0.000 | blank |
| CurbRamp | 44 | 3+ | 18 | 0 | 0.000 |  | blank |
| NoCurbRamp | 42 | 1 | 489 | 171 | 0.094 | 0.146 |  |
| NoCurbRamp | 42 | 2 | 227 | 17 | 0.053 | 0.176 | blank |
| NoCurbRamp | 42 | 3+ | 320 | 3 | 0.034 | 0.000 | blank |
| NoCurbRamp | 43 | 1 | 476 | 171 | 0.139 | 0.099 |  |
| NoCurbRamp | 43 | 2 | 250 | 11 | 0.072 | 0.000 | blank |
| NoCurbRamp | 43 | 3+ | 318 | 0 | 0.044 |  | blank |
| NoCurbRamp | 44 | 1 | 453 | 163 | 0.113 | 0.098 |  |
| NoCurbRamp | 44 | 2 | 232 | 12 | 0.103 | 0.083 | blank |
| NoCurbRamp | 44 | 3+ | 348 | 8 | 0.026 | 0.000 | blank |
| Obstacle | 42 | 1 | 265 | 100 | 0.143 | 0.120 |  |
| Obstacle | 42 | 2 | 81 | 5 | 0.086 | 0.600 | blank |
| Obstacle | 42 | 3+ | 142 | 2 | 0.028 | 0.000 | blank |
| Obstacle | 43 | 1 | 263 | 90 | 0.156 | 0.133 |  |
| Obstacle | 43 | 2 | 88 | 13 | 0.080 | 0.231 | blank |
| Obstacle | 43 | 3+ | 139 | 0 | 0.079 |  | blank |
| Obstacle | 44 | 1 | 248 | 82 | 0.097 | 0.134 |  |
| Obstacle | 44 | 2 | 97 | 3 | 0.124 | 0.000 | blank |
| Obstacle | 44 | 3+ | 158 | 0 | 0.082 |  | blank |
| SurfaceProblem | 42 | 1 | 235 | 90 | 0.149 | 0.111 |  |
| SurfaceProblem | 42 | 2 | 92 | 5 | 0.087 | 0.000 | blank |
| SurfaceProblem | 42 | 3+ | 141 | 0 | 0.050 |  | blank |
| SurfaceProblem | 43 | 1 | 249 | 89 | 0.149 | 0.146 |  |
| SurfaceProblem | 43 | 2 | 70 | 0 | 0.100 |  | blank |
| SurfaceProblem | 43 | 3+ | 148 | 3 | 0.027 | 0.000 | blank |
| SurfaceProblem | 44 | 1 | 242 | 78 | 0.161 | 0.167 |  |
| SurfaceProblem | 44 | 2 | 95 | 9 | 0.116 | 0.111 | blank |
| SurfaceProblem | 44 | 3+ | 138 | 0 | 0.072 |  | blank |
| Crosswalk | 42 | 1 | 58 | 23 | 0.052 | 0.087 | blank |
| Crosswalk | 42 | 2 | 25 | 3 | 0.000 | 0.000 | blank |
| Crosswalk | 42 | 3+ | 35 | 0 | 0.000 |  | blank |
| Crosswalk | 43 | 1 | 64 | 25 | 0.031 | 0.080 | blank |
| Crosswalk | 43 | 2 | 25 | 3 | 0.000 | 0.000 | blank |
| Crosswalk | 43 | 3+ | 30 | 0 | 0.000 |  | blank |
| Crosswalk | 44 | 1 | 51 | 30 | 0.059 | 0.033 |  |
| Crosswalk | 44 | 2 | 31 | 1 | 0.000 | 0.000 | blank |
| Crosswalk | 44 | 3+ | 31 | 3 | 0.000 | 0.000 | blank |

Per type (descriptive):

| Type | error | true-class probability |
|---|---:|---:|
| CurbRamp | -0.0202 [-0.0661, +0.0214]; t [-0.0947, +0.0532] | +0.0180 [-0.0226, +0.0602]; t [-0.0604, +0.0974] |
| NoCurbRamp | +0.0002 [-0.0327, +0.0322]; t [-0.1169, +0.1179] | +0.0049 [-0.0256, +0.0366]; t [-0.0968, +0.1060] |
| Obstacle | +0.0045 [-0.0491, +0.0521]; t [-0.0837, +0.0894] | +0.0023 [-0.0435, +0.0534]; t [-0.1066, +0.1154] |
| SurfaceProblem | +0.0121 [-0.0369, +0.0608]; t [-0.0457, +0.0689] | -0.0112 [-0.0582, +0.0356]; t [-0.0781, +0.0570] |
| Crosswalk | +0.0255 [-0.0672, +0.1177] | -0.0278 [-0.1112, +0.0545] |

Descriptive extensions (each against the same unexposed rows):

| Rows | error | true-class probability |
|---|---:|---:|
| exposed through the same panorama | +0.0011 [-0.0216, +0.0217]; t [-0.0376, +0.0400] | +0.0018 [-0.0188, +0.0234]; t [-0.0412, +0.0447] |
| exposed only by a nearby label | +0.0016 [-0.0300, +0.0352]; t [-0.0485, +0.0513] | +0.0033 [-0.0285, +0.0334]; t [-0.0347, +0.0415] |
| a train companion of the same class | -0.0394 [-0.0599, -0.0193]; t [-0.0532, -0.0255] | +0.0426 [+0.0236, +0.0625]; t [+0.0302, +0.0549] |
| train companions of the opposite class only | +0.3094 [+0.2525, +0.3661]; t [+0.1893, +0.4276] | -0.3058 [-0.3604, -0.2517]; t [-0.4208, -0.1894] |
| chain-only (train companion further along the merged group) | +0.0204 [-0.0354, +0.0783]; t [-0.0013, +0.0440] | -0.0154 [-0.0711, +0.0374]; t [-0.0735, +0.0373] |
| val rows (checkpoint selection used val) | -0.0124 [-0.0340, +0.0098]; t [-0.0624, +0.0377] | +0.0134 [-0.0072, +0.0351]; t [-0.0321, +0.0588] |

## Inflation: AUC(L on its test) - AUC(G on its test)

The multi-member part of test is a different row set in each arm, so the comparison is unpaired where it matters.

| Type | test | val |
|---|---:|---:|
| CurbRamp | +0.0008 [-0.0055, +0.0076] | -0.0035 [-0.0099, +0.0028] |
| NoCurbRamp | -0.0021 [-0.0124, +0.0092] | +0.0054 [-0.0039, +0.0148] |
| Obstacle | +0.0094 [-0.0015, +0.0204] | +0.0062 [-0.0069, +0.0195] |
| SurfaceProblem | +0.0033 [-0.0128, +0.0195] | +0.0017 [-0.0114, +0.0144] |
| Crosswalk | +0.0042 [-0.0087, +0.0211] | +0.0019 [-0.0085, +0.0120] |
| pooled (macro) | +0.0031 [-0.0024, +0.0094]; t [-0.0025, +0.0088] | +0.0023 [-0.0021, +0.0070]; t [-0.0011, +0.0058] |

| Type | Δ AUC on the multi-member part | its share of test | product |
|---|---:|---:|---:|
| CurbRamp | +0.0113 | 0.232 | +0.0026 |
| NoCurbRamp | -0.0080 | 0.484 | -0.0039 |
| Obstacle | +0.0245 | 0.264 | +0.0065 |
| SurfaceProblem | +0.0162 | 0.252 | +0.0041 |
| Crosswalk | +0.0099 | 0.337 | +0.0033 |

## Secondary

| Quantity | pooled (macro over types) |
|---|---:|
| held-out Δ, L - G on identical test_heldout rows | +0.0067 [-0.0054, +0.0182]; t [-0.0117, +0.0251] |
| singleton test rows, L - G (identical rows) | +0.0001 [-0.0056, +0.0051]; t [-0.0077, +0.0080] |
| gap of gaps, (L test - L held-out) - (G test - G held-out) | -0.0036 [-0.0166, +0.0118] |
