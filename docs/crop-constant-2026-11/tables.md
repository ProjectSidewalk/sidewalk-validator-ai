# Crop-constant sweep: generated tables

Generated from `compare.json` (code at `f5c8a78d6310c2a49655a5dbcdeecd7fd87f77b2`, dirty False); seeds 42, 43, 44, 45, 46; level 1 - 0.05 / 2.

## Rule read-out (R3 as amended)

**Outcome: no_change.** No arm passes every swept type: 6100 stays, and the curve is the deliverable.

Caveat: With 5 registered seeds, (1/5)^5 = 0.032 % of hierarchical replicates draw one given seed only (for example the worst), so the hierarchical level is nominal.

| type | arm | Δ test (seed mean) | registered interval | hierarchical interval | seed Δs | within-city Δ test | held-out within-city Δ | verdict | why | lower half-width |
|---|---|---|---|---|---|---|---|---|---|---|
| CurbRamp | c4000 | -0.0044 | [-0.0103, +0.0011] | [-0.0112, +0.0021] | -0.0080, -0.0073, -0.0034, -0.0006, -0.0026 | -0.0040 | -0.0095 | fail | registered lower bound -0.0103 is not above 0 | +0.0068 |
| CurbRamp | c8000 | -0.0001 | [-0.0045, +0.0039] | [-0.0064, +0.0060] | +0.0001, +0.0022, -0.0060, +0.0042, -0.0010 | -0.0016 | -0.0134 | fail | registered lower bound -0.0045 is not above 0 | +0.0063 |
| SurfaceProblem | c4000 | -0.0007 | [-0.0084, +0.0066] | [-0.0110, +0.0089] | -0.0034, -0.0076, +0.0069, +0.0021, -0.0016 | +0.0066 | -0.0089 | fail | registered lower bound -0.0084 is not above 0 | +0.0103 |
| SurfaceProblem | c8000 | -0.0041 | [-0.0097, +0.0018] | [-0.0113, +0.0036] | -0.0003, -0.0092, -0.0033, -0.0041, -0.0035 | -0.0051 | -0.0040 | fail | registered lower bound -0.0097 is not above 0 | +0.0073 |

Lower half-width: the Δ test minus the lower of the two lower bounds. It is not a minimum detectable difference: a true Δ of that size would clear 0 only about half the time. The upper ends of the two intervals bound the gains the data allow. Within-city Δ test is reported beside the pooled one and decides nothing.

## Test AUC per seed

| type | arm | s42 | s43 | s44 | s45 | s46 |
|---|---|---|---|---|---|---|
| CurbRamp | c4000 | 0.9578 | 0.9575 | 0.9606 | 0.9602 | 0.9592 |
| CurbRamp | c6100 | 0.9658 | 0.9648 | 0.9640 | 0.9608 | 0.9618 |
| CurbRamp | c8000 | 0.9659 | 0.9671 | 0.9580 | 0.9650 | 0.9608 |
| SurfaceProblem | c4000 | 0.8927 | 0.8976 | 0.9027 | 0.8959 | 0.8954 |
| SurfaceProblem | c6100 | 0.8961 | 0.9052 | 0.8958 | 0.8938 | 0.8970 |
| SurfaceProblem | c8000 | 0.8957 | 0.8960 | 0.8926 | 0.8897 | 0.8935 |

## Negative control (decides nothing)

Stored round-3 6100 predictions minus the regenerated c6100, seeds 42 to 44. Stored seed 42 came from `fine_tune.slurm` (4 workers), 43 and 44 from `confident_learning.slurm` (7 workers).

| type | Δ | registered interval | hierarchical interval | seed Δs | note |
|---|---|---|---|---|---|
| CurbRamp | +0.0004 | [-0.0028, +0.0039] | [-0.0046, +0.0051] | +0.0018, +0.0007, -0.0013 | |
| SurfaceProblem | +0.0003 | [-0.0041, +0.0048] | [-0.0074, +0.0078] | -0.0005, +0.0046, -0.0032 | |

## Held-out deployments (reported, not deciding)

| type | arm | pooled Δ | registered | hierarchical | within-city Δ | registered | hierarchical |
|---|---|---|---|---|---|---|---|
| CurbRamp | c4000 | -0.0037 | [-0.0165, +0.0077] | [-0.0216, +0.0131] | -0.0095 | [-0.0343, +0.0131] | [-0.0418, +0.0224] |
| CurbRamp | c8000 | -0.0061 | [-0.0178, +0.0060] | [-0.0222, +0.0104] | -0.0134 | [-0.0364, +0.0081] | [-0.0525, +0.0214] |
| SurfaceProblem | c4000 | +0.0169 | [-0.0014, +0.0369] | [-0.0101, +0.0469] | -0.0089 | [-0.0356, +0.0165] | [-0.0420, +0.0245] |
| SurfaceProblem | c8000 | -0.0127 | [-0.0302, +0.0047] | [-0.0517, +0.0194] | -0.0040 | [-0.0248, +0.0165] | [-0.0405, +0.0309] |

Leave one held-out deployment out (pooled Δ on the remaining held-out rows):

| type | arm | left out | rows left out | rows kept | Δ |
|---|---|---|---|---|---|
| CurbRamp | c4000 | non-public deployment B | 202 | 344 | -0.0098 |
| CurbRamp | c4000 | tucson-az | 60 | 486 | -0.0029 |
| CurbRamp | c4000 | non-public deployment A | 284 | 262 | -0.0049 |
| CurbRamp | c8000 | non-public deployment B | 202 | 344 | -0.0099 |
| CurbRamp | c8000 | tucson-az | 60 | 486 | -0.0066 |
| CurbRamp | c8000 | non-public deployment A | 284 | 262 | -0.0102 |
| SurfaceProblem | c4000 | non-public deployment B | 262 | 585 | +0.0245 |
| SurfaceProblem | c4000 | tucson-az | 229 | 618 | -0.0072 |
| SurfaceProblem | c4000 | non-public deployment A | 356 | 491 | +0.0231 |
| SurfaceProblem | c8000 | non-public deployment B | 262 | 585 | +0.0030 |
| SurfaceProblem | c8000 | tucson-az | 229 | 618 | -0.0147 |
| SurfaceProblem | c8000 | non-public deployment A | 356 | 491 | -0.0214 |

## Slices (seed-mean Δ beside the baseline AUC; training counts from c6100's train rows)

| type | split | by | slice | arm | n | n incorrect | baseline AUC | arm AUC | Δ | train n | thin | max city share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CurbRamp | test_heldout | severity | (none) | c4000 | 24 | 20 |  |  |  | 454 |  | 83% |
| CurbRamp | test_heldout | severity | 1 | c4000 | 444 | 171 | 0.9138 | 0.9071 | -0.0067 | 5083 |  | 57% |
| CurbRamp | test_heldout | severity | 2 | c4000 | 55 | 27 | 0.8992 | 0.9138 | +0.0146 | 837 |  | 47% |
| CurbRamp | test_heldout | severity | 3 | c4000 | 23 | 10 |  |  |  | 551 |  | 61% |
| CurbRamp | test_heldout | tag | (none) | c4000 | 329 | 150 | 0.9262 | 0.9216 | -0.0046 | 3933 |  | 60% |
| CurbRamp | test_heldout | tag | debris / pooled water | c4000 | 8 | 1 |  |  |  | 74 | yes | 88% |
| CurbRamp | test_heldout | tag | missing tactile warning | c4000 | 141 | 45 | 0.8356 | 0.8463 | +0.0108 | 1482 |  | 50% |
| CurbRamp | test_heldout | tag | narrow | c4000 | 18 | 6 |  |  |  | 451 |  | 56% |
| CurbRamp | test_heldout | tag | not enough landing space | c4000 | 22 | 0 |  |  |  | 348 |  | 77% |
| CurbRamp | test_heldout | tag | not level with street | c4000 | 28 | 14 |  |  |  | 513 |  | 68% |
| CurbRamp | test_heldout | tag | points into traffic | c4000 | 73 | 22 | 0.9508 | 0.9351 | -0.0157 | 770 |  | 51% |
| CurbRamp | test_heldout | tag | steep | c4000 | 5 | 2 |  |  |  | 226 |  | 60% |
| CurbRamp | test_heldout | tag | surface problem | c4000 | 20 | 9 |  |  |  | 351 |  | 55% |
| CurbRamp | test_heldout | crop_half_px_quartile | Q1 (76, 172] | c4000 | 137 | 52 | 0.8418 | 0.8328 | -0.0090 | 1647 |  | 60% |
| CurbRamp | test_heldout | crop_half_px_quartile | Q2 (172, 241] | c4000 | 137 | 44 | 0.9043 | 0.9126 | +0.0083 | 1921 |  | 50% |
| CurbRamp | test_heldout | crop_half_px_quartile | Q3 (241, 335] | c4000 | 136 | 57 | 0.9223 | 0.9121 | -0.0102 | 2028 |  | 46% |
| CurbRamp | test_heldout | crop_half_px_quartile | Q4 (335, 545] | c4000 | 136 | 75 | 0.9354 | 0.9288 | -0.0066 | 1329 |  | 64% |
| CurbRamp | test_heldout | capture_year | 2007-2012 | c4000 | 6 | 0 |  |  |  | 235 |  | 100% |
| CurbRamp | test_heldout | capture_year | 2013-2017 | c4000 | 33 | 16 | 0.8485 | 0.8717 | +0.0232 | 406 |  | 55% |
| CurbRamp | test_heldout | capture_year | 2018-2019 | c4000 | 5 | 0 |  |  |  | 2828 |  | 80% |
| CurbRamp | test_heldout | capture_year | 2020-2022 | c4000 | 358 | 172 | 0.8885 | 0.8820 | -0.0065 | 2097 |  | 74% |
| CurbRamp | test_heldout | capture_year | 2023-2026 | c4000 | 144 | 40 | 0.9380 | 0.9361 | -0.0019 | 1359 |  | 62% |
| CurbRamp | test | severity | (none) | c4000 | 101 | 50 | 0.9851 | 0.9791 | -0.0060 | 454 |  | 36% |
| CurbRamp | test | severity | 1 | c4000 | 1080 | 421 | 0.9659 | 0.9619 | -0.0040 | 5083 |  | 27% |
| CurbRamp | test | severity | 2 | c4000 | 196 | 122 | 0.9338 | 0.9226 | -0.0112 | 837 |  | 20% |
| CurbRamp | test | severity | 3 | c4000 | 102 | 74 | 0.9079 | 0.9176 | +0.0097 | 551 |  | 29% |
| CurbRamp | test | tag | (none) | c4000 | 862 | 341 | 0.9684 | 0.9630 | -0.0054 | 3933 |  | 28% |
| CurbRamp | test | tag | debris / pooled water | c4000 | 9 | 0 |  |  |  | 74 | yes | 67% |
| CurbRamp | test | tag | missing tactile warning | c4000 | 303 | 147 | 0.9315 | 0.9216 | -0.0099 | 1482 |  | 21% |
| CurbRamp | test | tag | narrow | c4000 | 95 | 57 | 0.9191 | 0.9482 | +0.0292 | 451 |  | 23% |
| CurbRamp | test | tag | not aligned with crosswalk | c4000 | 3 | 1 |  |  |  | 35 | yes | 100% |
| CurbRamp | test | tag | not enough landing space | c4000 | 69 | 32 | 0.9644 | 0.9690 | +0.0046 | 348 |  | 19% |
| CurbRamp | test | tag | not level with street | c4000 | 123 | 93 | 0.9392 | 0.9130 | -0.0262 | 513 |  | 21% |
| CurbRamp | test | tag | parallel lines | c4000 | 7 | 0 |  |  |  | 14 | yes | 100% |
| CurbRamp | test | tag | points into traffic | c4000 | 156 | 64 | 0.9846 | 0.9794 | -0.0052 | 770 |  | 28% |
| CurbRamp | test | tag | steep | c4000 | 50 | 41 | 0.9491 | 0.9534 | +0.0043 | 226 |  | 28% |
| CurbRamp | test | tag | surface problem | c4000 | 79 | 41 | 0.9218 | 0.9250 | +0.0032 | 351 |  | 28% |
| CurbRamp | test | crop_half_px_quartile | Q1 (76, 181] | c4000 | 372 | 138 | 0.9568 | 0.9480 | -0.0087 | 1893 |  | 20% |
| CurbRamp | test | crop_half_px_quartile | Q2 (181, 239] | c4000 | 368 | 135 | 0.9625 | 0.9547 | -0.0078 | 1629 |  | 23% |
| CurbRamp | test | crop_half_px_quartile | Q3 (239, 314] | c4000 | 372 | 169 | 0.9614 | 0.9573 | -0.0042 | 1685 |  | 24% |
| CurbRamp | test | crop_half_px_quartile | Q4 (314, 678] | c4000 | 367 | 225 | 0.9635 | 0.9627 | -0.0008 | 1718 |  | 33% |
| CurbRamp | test | capture_year | 2007-2012 | c4000 | 41 | 22 | 0.9211 | 0.9445 | +0.0234 | 235 |  | 56% |
| CurbRamp | test | capture_year | 2013-2017 | c4000 | 80 | 42 | 0.9227 | 0.9216 | -0.0011 | 406 |  | 25% |
| CurbRamp | test | capture_year | 2018-2019 | c4000 | 604 | 332 | 0.9674 | 0.9668 | -0.0006 | 2828 |  | 49% |
| CurbRamp | test | capture_year | 2020-2022 | c4000 | 450 | 175 | 0.9655 | 0.9570 | -0.0085 | 2097 |  | 16% |
| CurbRamp | test | capture_year | 2023-2026 | c4000 | 304 | 96 | 0.9624 | 0.9494 | -0.0130 | 1359 |  | 45% |
| CurbRamp | test_heldout | severity | (none) | c8000 | 24 | 20 |  |  |  | 454 |  | 83% |
| CurbRamp | test_heldout | severity | 1 | c8000 | 444 | 171 | 0.9138 | 0.9072 | -0.0066 | 5083 |  | 57% |
| CurbRamp | test_heldout | severity | 2 | c8000 | 55 | 27 | 0.8992 | 0.8790 | -0.0202 | 837 |  | 47% |
| CurbRamp | test_heldout | severity | 3 | c8000 | 23 | 10 |  |  |  | 551 |  | 61% |
| CurbRamp | test_heldout | tag | (none) | c8000 | 329 | 150 | 0.9262 | 0.9228 | -0.0034 | 3933 |  | 60% |
| CurbRamp | test_heldout | tag | debris / pooled water | c8000 | 8 | 1 |  |  |  | 74 | yes | 88% |
| CurbRamp | test_heldout | tag | missing tactile warning | c8000 | 141 | 45 | 0.8356 | 0.8127 | -0.0228 | 1482 |  | 50% |
| CurbRamp | test_heldout | tag | narrow | c8000 | 18 | 6 |  |  |  | 451 |  | 56% |
| CurbRamp | test_heldout | tag | not enough landing space | c8000 | 22 | 0 |  |  |  | 348 |  | 77% |
| CurbRamp | test_heldout | tag | not level with street | c8000 | 28 | 14 |  |  |  | 513 |  | 68% |
| CurbRamp | test_heldout | tag | points into traffic | c8000 | 73 | 22 | 0.9508 | 0.9513 | +0.0005 | 770 |  | 51% |
| CurbRamp | test_heldout | tag | steep | c8000 | 5 | 2 |  |  |  | 226 |  | 60% |
| CurbRamp | test_heldout | tag | surface problem | c8000 | 20 | 9 |  |  |  | 351 |  | 55% |
| CurbRamp | test_heldout | crop_half_px_quartile | Q1 (76, 172] | c8000 | 137 | 52 | 0.8418 | 0.8360 | -0.0058 | 1647 |  | 60% |
| CurbRamp | test_heldout | crop_half_px_quartile | Q2 (172, 241] | c8000 | 137 | 44 | 0.9043 | 0.9001 | -0.0043 | 1921 |  | 50% |
| CurbRamp | test_heldout | crop_half_px_quartile | Q3 (241, 335] | c8000 | 136 | 57 | 0.9223 | 0.9151 | -0.0072 | 2028 |  | 46% |
| CurbRamp | test_heldout | crop_half_px_quartile | Q4 (335, 545] | c8000 | 136 | 75 | 0.9354 | 0.9254 | -0.0099 | 1329 |  | 64% |
| CurbRamp | test_heldout | capture_year | 2007-2012 | c8000 | 6 | 0 |  |  |  | 235 |  | 100% |
| CurbRamp | test_heldout | capture_year | 2013-2017 | c8000 | 33 | 16 | 0.8485 | 0.8695 | +0.0210 | 406 |  | 55% |
| CurbRamp | test_heldout | capture_year | 2018-2019 | c8000 | 5 | 0 |  |  |  | 2828 |  | 80% |
| CurbRamp | test_heldout | capture_year | 2020-2022 | c8000 | 358 | 172 | 0.8885 | 0.8788 | -0.0097 | 2097 |  | 74% |
| CurbRamp | test_heldout | capture_year | 2023-2026 | c8000 | 144 | 40 | 0.9380 | 0.9345 | -0.0035 | 1359 |  | 62% |
| CurbRamp | test | severity | (none) | c8000 | 101 | 50 | 0.9851 | 0.9853 | +0.0001 | 454 |  | 36% |
| CurbRamp | test | severity | 1 | c8000 | 1080 | 421 | 0.9659 | 0.9664 | +0.0005 | 5083 |  | 27% |
| CurbRamp | test | severity | 2 | c8000 | 196 | 122 | 0.9338 | 0.9358 | +0.0020 | 837 |  | 20% |
| CurbRamp | test | severity | 3 | c8000 | 102 | 74 | 0.9079 | 0.9020 | -0.0059 | 551 |  | 29% |
| CurbRamp | test | tag | (none) | c8000 | 862 | 341 | 0.9684 | 0.9714 | +0.0030 | 3933 |  | 28% |
| CurbRamp | test | tag | debris / pooled water | c8000 | 9 | 0 |  |  |  | 74 | yes | 67% |
| CurbRamp | test | tag | missing tactile warning | c8000 | 303 | 147 | 0.9315 | 0.9222 | -0.0093 | 1482 |  | 21% |
| CurbRamp | test | tag | narrow | c8000 | 95 | 57 | 0.9191 | 0.9172 | -0.0018 | 451 |  | 23% |
| CurbRamp | test | tag | not aligned with crosswalk | c8000 | 3 | 1 |  |  |  | 35 | yes | 100% |
| CurbRamp | test | tag | not enough landing space | c8000 | 69 | 32 | 0.9644 | 0.9495 | -0.0149 | 348 |  | 19% |
| CurbRamp | test | tag | not level with street | c8000 | 123 | 93 | 0.9392 | 0.9291 | -0.0102 | 513 |  | 21% |
| CurbRamp | test | tag | parallel lines | c8000 | 7 | 0 |  |  |  | 14 | yes | 100% |
| CurbRamp | test | tag | points into traffic | c8000 | 156 | 64 | 0.9846 | 0.9731 | -0.0115 | 770 |  | 28% |
| CurbRamp | test | tag | steep | c8000 | 50 | 41 | 0.9491 | 0.9431 | -0.0060 | 226 |  | 28% |
| CurbRamp | test | tag | surface problem | c8000 | 79 | 41 | 0.9218 | 0.9320 | +0.0102 | 351 |  | 28% |
| CurbRamp | test | crop_half_px_quartile | Q1 (76, 181] | c8000 | 372 | 138 | 0.9568 | 0.9565 | -0.0002 | 1893 |  | 20% |
| CurbRamp | test | crop_half_px_quartile | Q2 (181, 239] | c8000 | 368 | 135 | 0.9625 | 0.9617 | -0.0009 | 1629 |  | 23% |
| CurbRamp | test | crop_half_px_quartile | Q3 (239, 314] | c8000 | 372 | 169 | 0.9614 | 0.9626 | +0.0012 | 1685 |  | 24% |
| CurbRamp | test | crop_half_px_quartile | Q4 (314, 678] | c8000 | 367 | 225 | 0.9635 | 0.9662 | +0.0027 | 1718 |  | 33% |
| CurbRamp | test | capture_year | 2007-2012 | c8000 | 41 | 22 | 0.9211 | 0.9483 | +0.0273 | 235 |  | 56% |
| CurbRamp | test | capture_year | 2013-2017 | c8000 | 80 | 42 | 0.9227 | 0.9350 | +0.0122 | 406 |  | 25% |
| CurbRamp | test | capture_year | 2018-2019 | c8000 | 604 | 332 | 0.9674 | 0.9639 | -0.0034 | 2828 |  | 49% |
| CurbRamp | test | capture_year | 2020-2022 | c8000 | 450 | 175 | 0.9655 | 0.9650 | -0.0005 | 2097 |  | 16% |
| CurbRamp | test | capture_year | 2023-2026 | c8000 | 304 | 96 | 0.9624 | 0.9652 | +0.0028 | 1359 |  | 45% |
| SurfaceProblem | test_heldout | severity | (none) | c4000 | 25 | 17 |  |  |  | 658 |  | 36% |
| SurfaceProblem | test_heldout | severity | 1 | c4000 | 574 | 337 | 0.7039 | 0.7196 | +0.0158 | 5050 |  | 49% |
| SurfaceProblem | test_heldout | severity | 2 | c4000 | 174 | 79 | 0.6954 | 0.7281 | +0.0327 | 2959 |  | 40% |
| SurfaceProblem | test_heldout | severity | 3 | c4000 | 74 | 43 | 0.7902 | 0.7742 | -0.0161 | 1833 |  | 45% |
| SurfaceProblem | test_heldout | tag | (none) | c4000 | 20 | 12 |  |  |  | 1490 |  | 65% |
| SurfaceProblem | test_heldout | tag | brick/cobblestone | c4000 | 288 | 191 | 0.5929 | 0.5820 | -0.0109 | 337 |  | 93% |
| SurfaceProblem | test_heldout | tag | bumpy | c4000 | 63 | 13 | 0.7075 | 0.8035 | +0.0960 | 1982 |  | 51% |
| SurfaceProblem | test_heldout | tag | construction | c4000 | 6 | 5 |  |  |  | 44 | yes | 100% |
| SurfaceProblem | test_heldout | tag | cracks | c4000 | 113 | 28 | 0.8529 | 0.8687 | +0.0158 | 3031 |  | 85% |
| SurfaceProblem | test_heldout | tag | debris | c4000 | 29 | 5 |  |  |  | 66 | yes | 93% |
| SurfaceProblem | test_heldout | tag | grass | c4000 | 57 | 17 | 0.8346 | 0.8656 | +0.0310 | 2636 |  | 70% |
| SurfaceProblem | test_heldout | tag | height difference | c4000 | 31 | 16 | 0.9508 | 0.9058 | -0.0450 | 770 |  | 65% |
| SurfaceProblem | test_heldout | tag | narrow sidewalk | c4000 | 148 | 120 | 0.6684 | 0.6638 | -0.0045 | 1160 |  | 59% |
| SurfaceProblem | test_heldout | tag | rail/tram track | c4000 | 20 | 9 |  |  |  | 25 | yes | 65% |
| SurfaceProblem | test_heldout | tag | sand/gravel | c4000 | 80 | 39 | 0.5627 | 0.5675 | +0.0048 | 284 |  | 78% |
| SurfaceProblem | test_heldout | tag | uneven/slanted | c4000 | 94 | 38 | 0.6674 | 0.7354 | +0.0680 | 1574 |  | 36% |
| SurfaceProblem | test_heldout | tag | utility panel | c4000 | 68 | 32 | 0.5955 | 0.6003 | +0.0049 | 904 |  | 56% |
| SurfaceProblem | test_heldout | tag | very broken | c4000 | 21 | 8 |  |  |  | 625 |  | 62% |
| SurfaceProblem | test_heldout | crop_half_px_quartile | Q1 (77, 208] | c4000 | 212 | 132 | 0.6955 | 0.7221 | +0.0266 | 3104 |  | 43% |
| SurfaceProblem | test_heldout | crop_half_px_quartile | Q2 (208, 273] | c4000 | 213 | 132 | 0.7371 | 0.7685 | +0.0314 | 3019 |  | 34% |
| SurfaceProblem | test_heldout | crop_half_px_quartile | Q3 (273, 354] | c4000 | 211 | 120 | 0.7015 | 0.7162 | +0.0148 | 2693 |  | 45% |
| SurfaceProblem | test_heldout | crop_half_px_quartile | Q4 (354, 809] | c4000 | 211 | 92 | 0.7406 | 0.7302 | -0.0104 | 1684 |  | 55% |
| SurfaceProblem | test_heldout | capture_year | 2007-2012 | c4000 | 7 | 3 |  |  |  | 383 |  | 57% |
| SurfaceProblem | test_heldout | capture_year | 2013-2017 | c4000 | 34 | 23 | 0.8229 | 0.8379 | +0.0150 | 494 |  | 41% |
| SurfaceProblem | test_heldout | capture_year | 2018-2019 | c4000 | 6 | 2 |  |  |  | 4427 |  | 67% |
| SurfaceProblem | test_heldout | capture_year | 2020-2022 | c4000 | 458 | 246 | 0.7095 | 0.6864 | -0.0231 | 3137 |  | 75% |
| SurfaceProblem | test_heldout | capture_year | 2023-2026 | c4000 | 342 | 202 | 0.7417 | 0.7767 | +0.0349 | 2059 |  | 60% |
| SurfaceProblem | test | severity | (none) | c4000 | 123 | 74 | 0.8750 | 0.8984 | +0.0234 | 658 |  | 27% |
| SurfaceProblem | test | severity | 1 | c4000 | 1107 | 517 | 0.9028 | 0.9050 | +0.0022 | 5050 |  | 25% |
| SurfaceProblem | test | severity | 2 | c4000 | 647 | 263 | 0.8898 | 0.8832 | -0.0066 | 2959 |  | 25% |
| SurfaceProblem | test | severity | 3 | c4000 | 378 | 145 | 0.9011 | 0.8942 | -0.0069 | 1833 |  | 25% |
| SurfaceProblem | test | tag | (none) | c4000 | 379 | 263 | 0.8917 | 0.8772 | -0.0146 | 1490 |  | 30% |
| SurfaceProblem | test | tag | brick/cobblestone | c4000 | 77 | 51 | 0.8456 | 0.8646 | +0.0189 | 337 |  | 53% |
| SurfaceProblem | test | tag | bumpy | c4000 | 437 | 174 | 0.9029 | 0.9009 | -0.0019 | 1982 |  | 30% |
| SurfaceProblem | test | tag | construction | c4000 | 19 | 5 |  |  |  | 44 | yes | 37% |
| SurfaceProblem | test | tag | cracks | c4000 | 662 | 161 | 0.8962 | 0.8974 | +0.0011 | 3031 |  | 27% |
| SurfaceProblem | test | tag | debris | c4000 | 14 | 6 |  |  |  | 66 | yes | 36% |
| SurfaceProblem | test | tag | grass | c4000 | 528 | 153 | 0.8749 | 0.8805 | +0.0056 | 2636 |  | 31% |
| SurfaceProblem | test | tag | height difference | c4000 | 163 | 32 | 0.9367 | 0.9162 | -0.0205 | 770 |  | 21% |
| SurfaceProblem | test | tag | narrow sidewalk | c4000 | 217 | 100 | 0.8422 | 0.8582 | +0.0160 | 1160 |  | 22% |
| SurfaceProblem | test | tag | rail/tram track | c4000 | 5 | 3 |  |  |  | 25 | yes | 40% |
| SurfaceProblem | test | tag | sand/gravel | c4000 | 65 | 29 | 0.8945 | 0.8953 | +0.0008 | 284 |  | 22% |
| SurfaceProblem | test | tag | uneven/slanted | c4000 | 328 | 97 | 0.8649 | 0.8686 | +0.0037 | 1574 |  | 28% |
| SurfaceProblem | test | tag | utility panel | c4000 | 162 | 98 | 0.9333 | 0.9274 | -0.0059 | 904 |  | 62% |
| SurfaceProblem | test | tag | very broken | c4000 | 113 | 30 | 0.9115 | 0.9014 | -0.0102 | 625 |  | 25% |
| SurfaceProblem | test | crop_half_px_quartile | Q1 (76, 200] | c4000 | 564 | 275 | 0.8970 | 0.8983 | +0.0013 | 2803 |  | 21% |
| SurfaceProblem | test | crop_half_px_quartile | Q2 (200, 256] | c4000 | 580 | 236 | 0.8806 | 0.8766 | -0.0040 | 2551 |  | 31% |
| SurfaceProblem | test | crop_half_px_quartile | Q3 (256, 318] | c4000 | 551 | 221 | 0.9049 | 0.9058 | +0.0009 | 2424 |  | 27% |
| SurfaceProblem | test | crop_half_px_quartile | Q4 (318, 1930] | c4000 | 560 | 267 | 0.9004 | 0.9003 | -0.0001 | 2722 |  | 20% |
| SurfaceProblem | test | capture_year | 2007-2012 | c4000 | 73 | 28 | 0.8816 | 0.9094 | +0.0278 | 383 |  | 62% |
| SurfaceProblem | test | capture_year | 2013-2017 | c4000 | 99 | 28 | 0.8354 | 0.8270 | -0.0084 | 494 |  | 17% |
| SurfaceProblem | test | capture_year | 2018-2019 | c4000 | 943 | 394 | 0.8764 | 0.8791 | +0.0027 | 4427 |  | 52% |
| SurfaceProblem | test | capture_year | 2020-2022 | c4000 | 657 | 303 | 0.9210 | 0.9228 | +0.0018 | 3137 |  | 18% |
| SurfaceProblem | test | capture_year | 2023-2026 | c4000 | 483 | 246 | 0.9146 | 0.9024 | -0.0122 | 2059 |  | 47% |
| SurfaceProblem | test_heldout | severity | (none) | c8000 | 25 | 17 |  |  |  | 658 |  | 36% |
| SurfaceProblem | test_heldout | severity | 1 | c8000 | 574 | 337 | 0.7039 | 0.6978 | -0.0061 | 5050 |  | 49% |
| SurfaceProblem | test_heldout | severity | 2 | c8000 | 174 | 79 | 0.6954 | 0.6505 | -0.0449 | 2959 |  | 40% |
| SurfaceProblem | test_heldout | severity | 3 | c8000 | 74 | 43 | 0.7902 | 0.7985 | +0.0083 | 1833 |  | 45% |
| SurfaceProblem | test_heldout | tag | (none) | c8000 | 20 | 12 |  |  |  | 1490 |  | 65% |
| SurfaceProblem | test_heldout | tag | brick/cobblestone | c8000 | 288 | 191 | 0.5929 | 0.5847 | -0.0082 | 337 |  | 93% |
| SurfaceProblem | test_heldout | tag | bumpy | c8000 | 63 | 13 | 0.7075 | 0.6515 | -0.0560 | 1982 |  | 51% |
| SurfaceProblem | test_heldout | tag | construction | c8000 | 6 | 5 |  |  |  | 44 | yes | 100% |
| SurfaceProblem | test_heldout | tag | cracks | c8000 | 113 | 28 | 0.8529 | 0.8337 | -0.0192 | 3031 |  | 85% |
| SurfaceProblem | test_heldout | tag | debris | c8000 | 29 | 5 |  |  |  | 66 | yes | 93% |
| SurfaceProblem | test_heldout | tag | grass | c8000 | 57 | 17 | 0.8346 | 0.8150 | -0.0196 | 2636 |  | 70% |
| SurfaceProblem | test_heldout | tag | height difference | c8000 | 31 | 16 | 0.9508 | 0.9850 | +0.0342 | 770 |  | 65% |
| SurfaceProblem | test_heldout | tag | narrow sidewalk | c8000 | 148 | 120 | 0.6684 | 0.6474 | -0.0210 | 1160 |  | 59% |
| SurfaceProblem | test_heldout | tag | rail/tram track | c8000 | 20 | 9 |  |  |  | 25 | yes | 65% |
| SurfaceProblem | test_heldout | tag | sand/gravel | c8000 | 80 | 39 | 0.5627 | 0.5715 | +0.0088 | 284 |  | 78% |
| SurfaceProblem | test_heldout | tag | uneven/slanted | c8000 | 94 | 38 | 0.6674 | 0.6589 | -0.0085 | 1574 |  | 36% |
| SurfaceProblem | test_heldout | tag | utility panel | c8000 | 68 | 32 | 0.5955 | 0.5188 | -0.0767 | 904 |  | 56% |
| SurfaceProblem | test_heldout | tag | very broken | c8000 | 21 | 8 |  |  |  | 625 |  | 62% |
| SurfaceProblem | test_heldout | crop_half_px_quartile | Q1 (77, 208] | c8000 | 212 | 132 | 0.6955 | 0.6773 | -0.0181 | 3104 |  | 43% |
| SurfaceProblem | test_heldout | crop_half_px_quartile | Q2 (208, 273] | c8000 | 213 | 132 | 0.7371 | 0.7177 | -0.0194 | 3019 |  | 34% |
| SurfaceProblem | test_heldout | crop_half_px_quartile | Q3 (273, 354] | c8000 | 211 | 120 | 0.7015 | 0.6921 | -0.0094 | 2693 |  | 45% |
| SurfaceProblem | test_heldout | crop_half_px_quartile | Q4 (354, 809] | c8000 | 211 | 92 | 0.7406 | 0.7337 | -0.0069 | 1684 |  | 55% |
| SurfaceProblem | test_heldout | capture_year | 2007-2012 | c8000 | 7 | 3 |  |  |  | 383 |  | 57% |
| SurfaceProblem | test_heldout | capture_year | 2013-2017 | c8000 | 34 | 23 | 0.8229 | 0.8249 | +0.0020 | 494 |  | 41% |
| SurfaceProblem | test_heldout | capture_year | 2018-2019 | c8000 | 6 | 2 |  |  |  | 4427 |  | 67% |
| SurfaceProblem | test_heldout | capture_year | 2020-2022 | c8000 | 458 | 246 | 0.7095 | 0.6954 | -0.0141 | 3137 |  | 75% |
| SurfaceProblem | test_heldout | capture_year | 2023-2026 | c8000 | 342 | 202 | 0.7417 | 0.7275 | -0.0143 | 2059 |  | 60% |
| SurfaceProblem | test | severity | (none) | c8000 | 123 | 74 | 0.8750 | 0.8760 | +0.0010 | 658 |  | 27% |
| SurfaceProblem | test | severity | 1 | c8000 | 1107 | 517 | 0.9028 | 0.8946 | -0.0082 | 5050 |  | 25% |
| SurfaceProblem | test | severity | 2 | c8000 | 647 | 263 | 0.8898 | 0.8857 | -0.0041 | 2959 |  | 25% |
| SurfaceProblem | test | severity | 3 | c8000 | 378 | 145 | 0.9011 | 0.9040 | +0.0030 | 1833 |  | 25% |
| SurfaceProblem | test | tag | (none) | c8000 | 379 | 263 | 0.8917 | 0.8907 | -0.0010 | 1490 |  | 30% |
| SurfaceProblem | test | tag | brick/cobblestone | c8000 | 77 | 51 | 0.8456 | 0.8484 | +0.0028 | 337 |  | 53% |
| SurfaceProblem | test | tag | bumpy | c8000 | 437 | 174 | 0.9029 | 0.9004 | -0.0024 | 1982 |  | 30% |
| SurfaceProblem | test | tag | construction | c8000 | 19 | 5 |  |  |  | 44 | yes | 37% |
| SurfaceProblem | test | tag | cracks | c8000 | 662 | 161 | 0.8962 | 0.8846 | -0.0116 | 3031 |  | 27% |
| SurfaceProblem | test | tag | debris | c8000 | 14 | 6 |  |  |  | 66 | yes | 36% |
| SurfaceProblem | test | tag | grass | c8000 | 528 | 153 | 0.8749 | 0.8840 | +0.0091 | 2636 |  | 31% |
| SurfaceProblem | test | tag | height difference | c8000 | 163 | 32 | 0.9367 | 0.9496 | +0.0129 | 770 |  | 21% |
| SurfaceProblem | test | tag | narrow sidewalk | c8000 | 217 | 100 | 0.8422 | 0.8430 | +0.0008 | 1160 |  | 22% |
| SurfaceProblem | test | tag | rail/tram track | c8000 | 5 | 3 |  |  |  | 25 | yes | 40% |
| SurfaceProblem | test | tag | sand/gravel | c8000 | 65 | 29 | 0.8945 | 0.9055 | +0.0109 | 284 |  | 22% |
| SurfaceProblem | test | tag | uneven/slanted | c8000 | 328 | 97 | 0.8649 | 0.8506 | -0.0143 | 1574 |  | 28% |
| SurfaceProblem | test | tag | utility panel | c8000 | 162 | 98 | 0.9333 | 0.9291 | -0.0042 | 904 |  | 62% |
| SurfaceProblem | test | tag | very broken | c8000 | 113 | 30 | 0.9115 | 0.8993 | -0.0122 | 625 |  | 25% |
| SurfaceProblem | test | crop_half_px_quartile | Q1 (76, 200] | c8000 | 564 | 275 | 0.8970 | 0.8997 | +0.0027 | 2803 |  | 21% |
| SurfaceProblem | test | crop_half_px_quartile | Q2 (200, 256] | c8000 | 580 | 236 | 0.8806 | 0.8733 | -0.0073 | 2551 |  | 31% |
| SurfaceProblem | test | crop_half_px_quartile | Q3 (256, 318] | c8000 | 551 | 221 | 0.9049 | 0.9010 | -0.0040 | 2424 |  | 27% |
| SurfaceProblem | test | crop_half_px_quartile | Q4 (318, 1930] | c8000 | 560 | 267 | 0.9004 | 0.8919 | -0.0085 | 2722 |  | 20% |
| SurfaceProblem | test | capture_year | 2007-2012 | c8000 | 73 | 28 | 0.8816 | 0.8728 | -0.0088 | 383 |  | 62% |
| SurfaceProblem | test | capture_year | 2013-2017 | c8000 | 99 | 28 | 0.8354 | 0.8409 | +0.0055 | 494 |  | 17% |
| SurfaceProblem | test | capture_year | 2018-2019 | c8000 | 943 | 394 | 0.8764 | 0.8702 | -0.0061 | 4427 |  | 52% |
| SurfaceProblem | test | capture_year | 2020-2022 | c8000 | 657 | 303 | 0.9210 | 0.9191 | -0.0019 | 3137 |  | 18% |
| SurfaceProblem | test | capture_year | 2023-2026 | c8000 | 483 | 246 | 0.9146 | 0.9100 | -0.0046 | 2059 |  | 47% |

## Recall at precision 0.92 (seed mean, test)

| type | arm | incorrect | correct |
|---|---|---|---|
| CurbRamp | c4000 | 0.8552 | 0.9062 |
| CurbRamp | c6100 | 0.8774 | 0.9190 |
| CurbRamp | c8000 | 0.8786 | 0.9202 |
| SurfaceProblem | c4000 | 0.2715 | 0.6377 |
| SurfaceProblem | c6100 | 0.0967 | 0.6414 |
| SurfaceProblem | c8000 | 0.1768 | 0.6545 |

## GPU per run (from the logs)

- CurbRamp c4000: s42 NVIDIA A100 80GB PCIe, s43 NVIDIA L40, s44 NVIDIA A40, s45 NVIDIA L40S, s46 NVIDIA A40
- CurbRamp c6100: s42 NVIDIA L40S, s43 NVIDIA A40, s44 NVIDIA A40, s45 NVIDIA L40S, s46 NVIDIA L40
- CurbRamp c8000: s42 NVIDIA L40, s43 NVIDIA A100 80GB PCIe, s44 NVIDIA A100 80GB PCIe, s45 NVIDIA A40, s46 NVIDIA A40
- SurfaceProblem c4000: s42 NVIDIA A100 80GB PCIe, s43 NVIDIA L40S, s44 NVIDIA A40, s45 NVIDIA A100 80GB PCIe, s46 NVIDIA L40S
- SurfaceProblem c6100: s42 NVIDIA A40, s43 NVIDIA L40, s44 NVIDIA A40, s45 NVIDIA A40, s46 NVIDIA A40
- SurfaceProblem c8000: s42 NVIDIA L40S, s43 NVIDIA A40, s44 NVIDIA L40, s45 NVIDIA A100 80GB PCIe, s46 NVIDIA A40
