# Split leak (issue #3): by severity and tag

One seed per arm: label-level (L) seed 42, grouped (G) seed 42. These are single-seed slices, not a result over every seed.

## CurbRamp

### CurbRamp, label-level (L) seed 42, own test, by severity

| Severity | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,075 | 656 / 419 | 0.966 [0.955, 0.976] | 0.919 | 27% | 5,074 |
| 2 | 197 | 78 / 119 | 0.961 [0.934, 0.981] | 0.904 | 21% | 846 |
| 3 | 106 | 29 / 77 | 0.941 [0.890, 0.979] | 0.858 | 30% | 547 |
| (none) | 101 | 49 / 52 | 0.987 [0.969, 0.998] | 0.931 | 36% | 458 |

### CurbRamp, label-level (L) seed 42, own test, by tag

| Tag | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| (none) | 858 | 518 / 340 | 0.970 [0.958, 0.980] | 0.925 | 28% | 3,926 |
| missing tactile warning | 295 | 154 / 141 | 0.940 [0.915, 0.965] | 0.875 | 23% | 1,493 |
| points into traffic | 156 | 91 / 65 | 0.988 [0.973, 0.998] | 0.929 | 26% | 778 |
| not level with street | 116 | 27 / 89 | 0.953 [0.913, 0.984] | 0.888 | 25% | 517 |
| narrow | 100 | 45 / 55 | 0.944 [0.900, 0.980] | 0.870 | 25% | 446 |
| surface problem | 79 | 42 / 37 | 0.922 [0.845, 0.974] | 0.848 | 30% | 351 |
| not enough landing space | 71 | 38 / 33 | 0.964 [0.919, 0.993] | 0.901 | 18% | 343 |
| steep | 51 | 10 / 41 | 0.906 [0.686, 1.000] | 0.922 | 35% | 230 |
| debris / pooled water | 12 | 12 / 0 |  |  | 50% | 72 ⚠ thin |
| not aligned with crosswalk | 6 | 5 / 1 |  |  | 100% | 33 ⚠ thin |
| parallel lines | 5 | 5 / 0 |  |  | 100% | 15 ⚠ thin |

### CurbRamp, grouped (G) seed 42, own test, by severity

| Severity | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,080 | 659 / 421 | 0.969 [0.959, 0.979] | 0.921 | 27% | 5,083 |
| 2 | 196 | 74 / 122 | 0.950 [0.915, 0.980] | 0.893 | 20% | 837 |
| 3 | 102 | 28 / 74 | 0.906 [0.820, 0.975] | 0.863 | 29% | 551 |
| (none) | 101 | 51 / 50 | 0.982 [0.960, 0.998] | 0.941 | 36% | 454 |

### CurbRamp, grouped (G) seed 42, own test, by tag

| Tag | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| (none) | 862 | 521 / 341 | 0.974 [0.963, 0.982] | 0.923 | 28% | 3,933 |
| missing tactile warning | 303 | 156 / 147 | 0.935 [0.902, 0.964] | 0.871 | 21% | 1,482 |
| points into traffic | 156 | 92 / 64 | 0.988 [0.969, 0.999] | 0.968 | 28% | 770 |
| not level with street | 123 | 30 / 93 | 0.933 [0.860, 0.990] | 0.902 | 21% | 513 |
| narrow | 95 | 38 / 57 | 0.925 [0.854, 0.977] | 0.853 | 23% | 451 |
| surface problem | 79 | 38 / 41 | 0.909 [0.832, 0.971] | 0.835 | 28% | 351 |
| not enough landing space | 69 | 37 / 32 | 0.952 [0.887, 0.995] | 0.899 | 19% | 348 |
| steep | 50 | 9 / 41 | 0.957 [0.881, 1.000] | 0.880 | 28% | 226 |
| debris / pooled water | 9 | 9 / 0 |  |  | 67% | 74 ⚠ thin |
| parallel lines | 7 | 7 / 0 |  |  | 100% | 14 ⚠ thin |
| not aligned with crosswalk | 3 | 2 / 1 |  |  | 100% | 35 ⚠ thin |

### CurbRamp, test_heldout (identical rows), L seed 42 - G seed 42, by severity

| Severity | n | incorrect | AUC, L | AUC, G | Δ [95% CI] | largest one-deployment share |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 444 | 171 | 0.925 | 0.913 | +0.012 [-0.005, +0.028] | 57% |
| 2 | 55 | 27 | 0.876 | 0.873 | +0.003 [-0.062, +0.063] | 47% |
| 3 | 23 | 10 |  |  |  | 61% |
| (none) | 24 | 20 |  |  |  | 83% |

### CurbRamp, test_heldout (identical rows), L seed 42 - G seed 42, by tag

| Tag | n | incorrect | AUC, L | AUC, G | Δ [95% CI] | largest one-deployment share |
|---|---:|---:|---:|---:|---:|---:|
| (none) | 329 | 150 | 0.944 | 0.925 | +0.019 [+0.001, +0.040] | 60% |
| missing tactile warning | 141 | 45 | 0.842 | 0.858 | -0.016 [-0.064, +0.032] | 50% |
| points into traffic | 73 | 22 | 0.930 | 0.937 | -0.007 [-0.046, +0.024] | 51% |
| not level with street | 28 | 14 |  |  |  | 68% |
| not enough landing space | 22 | 0 |  |  |  | 77% |
| surface problem | 20 | 9 |  |  |  | 55% |
| narrow | 18 | 6 |  |  |  | 56% |
| debris / pooled water | 8 | 1 |  |  |  | 88% |
| steep | 5 | 2 |  |  |  | 60% |

## NoCurbRamp

### NoCurbRamp, label-level (L) seed 42, own test, by severity

| Severity | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 361 | 114 / 247 | 0.912 [0.877, 0.945] | 0.853 | 30% | 1,780 |
| 2 | 777 | 437 / 340 | 0.917 [0.896, 0.939] | 0.853 | 45% | 3,581 |
| 3 | 1,323 | 835 / 488 | 0.934 [0.918, 0.950] | 0.895 | 34% | 6,160 |
| (none) | 152 | 57 / 95 | 0.915 [0.860, 0.959] | 0.836 | 33% | 678 |

### NoCurbRamp, label-level (L) seed 42, own test, by tag

| Tag | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| no alternate route | 1,021 | 724 / 297 | 0.931 [0.911, 0.949] | 0.888 | 39% | 4,711 |
| (none) | 968 | 445 / 523 | 0.939 [0.922, 0.956] | 0.895 | 34% | 4,611 |
| alternate route present | 498 | 233 / 265 | 0.881 [0.850, 0.908] | 0.817 | 36% | 2,267 |
| unclear if needed | 185 | 58 / 127 | 0.873 [0.811, 0.924] | 0.795 | 33% | 871 |

### NoCurbRamp, grouped (G) seed 42, own test, by severity

| Severity | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 340 | 110 / 230 | 0.894 [0.856, 0.930] | 0.868 | 34% | 1,839 |
| 2 | 743 | 429 / 314 | 0.915 [0.893, 0.935] | 0.844 | 48% | 3,595 |
| 3 | 1,391 | 859 / 532 | 0.946 [0.931, 0.959] | 0.902 | 35% | 6,074 |
| (none) | 139 | 45 / 94 | 0.918 [0.864, 0.962] | 0.856 | 42% | 691 |

### NoCurbRamp, grouped (G) seed 42, own test, by tag

| Tag | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| no alternate route | 1,032 | 718 / 314 | 0.944 [0.925, 0.961] | 0.902 | 41% | 4,670 |
| (none) | 979 | 451 / 528 | 0.945 [0.931, 0.960] | 0.891 | 35% | 4,631 |
| alternate route present | 478 | 231 / 247 | 0.879 [0.845, 0.911] | 0.816 | 37% | 2,300 |
| unclear if needed | 181 | 61 / 120 | 0.845 [0.766, 0.916] | 0.807 | 30% | 860 |

### NoCurbRamp, test_heldout (identical rows), L seed 42 - G seed 42, by severity

| Severity | n | incorrect | AUC, L | AUC, G | Δ [95% CI] | largest one-deployment share |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 149 | 138 | 0.897 | 0.781 | +0.115 [-0.046, +0.305] | 58% |
| 2 | 158 | 109 | 0.868 | 0.843 | +0.026 [-0.029, +0.080] | 82% |
| 3 | 418 | 122 | 0.903 | 0.873 | +0.030 [-0.000, +0.061] | 91% |
| (none) | 18 | 15 |  |  |  | 50% |

### NoCurbRamp, test_heldout (identical rows), L seed 42 - G seed 42, by tag

| Tag | n | incorrect | AUC, L | AUC, G | Δ [95% CI] | largest one-deployment share |
|---|---:|---:|---:|---:|---:|---:|
| no alternate route | 348 | 78 | 0.907 | 0.867 | +0.041 [+0.004, +0.076] | 92% |
| alternate route present | 209 | 178 | 0.919 | 0.856 | +0.063 [+0.000, +0.140] | 59% |
| (none) | 125 | 79 | 0.898 | 0.858 | +0.040 [-0.020, +0.107] | 65% |
| unclear if needed | 73 | 57 | 0.935 | 0.865 | +0.070 [+0.012, +0.152] | 78% |

## Obstacle

### Obstacle, label-level (L) seed 42, own test, by severity

| Severity | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 640 | 282 / 358 | 0.876 [0.849, 0.902] | 0.784 | 27% | 3,180 |
| 2 | 648 | 406 / 242 | 0.857 [0.825, 0.886] | 0.793 | 34% | 2,844 |
| 3 | 820 | 560 / 260 | 0.913 [0.888, 0.932] | 0.868 | 29% | 3,835 |
| (none) | 158 | 57 / 101 | 0.889 [0.835, 0.935] | 0.816 | 37% | 695 |

### Obstacle, label-level (L) seed 42, own test, by tag

| Tag | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| pole | 463 | 241 / 222 | 0.866 [0.834, 0.898] | 0.786 | 29% | 2,103 |
| (none) | 390 | 177 / 213 | 0.911 [0.878, 0.939] | 0.856 | 37% | 1,888 |
| parked car | 287 | 166 / 121 | 0.870 [0.826, 0.908] | 0.805 | 40% | 1,273 |
| vegetation | 253 | 166 / 87 | 0.844 [0.796, 0.890] | 0.767 | 37% | 1,117 |
| trash/recycling can | 217 | 153 / 64 | 0.935 [0.898, 0.965] | 0.880 | 52% | 1,070 |
| narrow | 195 | 141 / 54 | 0.879 [0.827, 0.925] | 0.826 | 28% | 926 |
| tree | 186 | 90 / 96 | 0.907 [0.865, 0.946] | 0.828 | 27% | 875 |
| parked scooter/motorcycle | 116 | 90 / 26 | 0.891 [0.823, 0.946] | 0.845 | 77% | 516 |
| sign | 103 | 64 / 39 | 0.930 [0.872, 0.972] | 0.835 | 47% | 483 |
| construction | 92 | 69 / 23 | 0.895 [0.818, 0.956] | 0.837 | 28% | 419 |
| fire hydrant | 78 | 37 / 41 | 0.927 [0.871, 0.972] | 0.833 | 35% | 358 |
| utility cabinet | 52 | 49 / 3 |  | 0.923 | 100% | 226 |
| parked bike | 37 | 23 / 14 | 0.929 [0.816, 0.988] | 0.811 | 46% | 198 |
| litter/garbage | 31 | 25 / 6 |  | 0.903 | 32% | 240 |
| garage entrance | 26 | 9 / 17 |  |  | 46% | 99 ⚠ thin |
| street vendor | 26 | 22 / 4 |  |  | 85% | 112 |
| stairs | 10 | 4 / 6 |  |  | 30% | 41 ⚠ thin |
| height difference | 9 | 6 / 3 |  |  | 33% | 75 ⚠ thin |
| mailbox | 8 | 4 / 4 |  |  | 75% | 40 ⚠ thin |

### Obstacle, grouped (G) seed 42, own test, by severity

| Severity | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 679 | 275 / 404 | 0.862 [0.832, 0.891] | 0.775 | 27% | 3,142 |
| 2 | 641 | 397 / 244 | 0.853 [0.820, 0.883] | 0.796 | 33% | 2,844 |
| 3 | 803 | 581 / 222 | 0.903 [0.877, 0.926] | 0.866 | 29% | 3,899 |
| (none) | 143 | 52 / 91 | 0.877 [0.811, 0.936] | 0.797 | 36% | 669 |

### Obstacle, grouped (G) seed 42, own test, by tag

| Tag | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| pole | 468 | 249 / 219 | 0.873 [0.838, 0.902] | 0.795 | 29% | 2,087 |
| (none) | 358 | 177 / 181 | 0.891 [0.855, 0.925] | 0.810 | 34% | 1,933 |
| parked car | 286 | 166 / 120 | 0.862 [0.816, 0.904] | 0.797 | 42% | 1,293 |
| trash/recycling can | 236 | 170 / 66 | 0.934 [0.899, 0.963] | 0.890 | 53% | 1,046 |
| vegetation | 230 | 152 / 78 | 0.831 [0.771, 0.885] | 0.787 | 37% | 1,136 |
| narrow | 204 | 156 / 48 | 0.881 [0.826, 0.928] | 0.824 | 29% | 908 |
| tree | 204 | 84 / 120 | 0.893 [0.844, 0.932] | 0.814 | 22% | 854 |
| parked scooter/motorcycle | 105 | 80 / 25 | 0.896 [0.812, 0.963] | 0.857 | 76% | 527 |
| construction | 99 | 76 / 23 | 0.816 [0.707, 0.902] | 0.808 | 30% | 416 |
| sign | 99 | 56 / 43 | 0.914 [0.849, 0.966] | 0.848 | 41% | 486 |
| fire hydrant | 82 | 37 / 45 | 0.865 [0.772, 0.937] | 0.817 | 41% | 354 |
| utility cabinet | 45 | 42 / 3 |  | 0.889 | 100% | 223 |
| parked bike | 41 | 25 / 16 | 0.960 [0.895, 1.000] | 0.854 | 49% | 191 |
| litter/garbage | 39 | 23 / 16 | 0.889 [0.759, 0.997] | 0.872 | 31% | 235 |
| garage entrance | 29 | 13 / 16 |  |  | 48% | 95 ⚠ thin |
| street vendor | 24 | 22 / 2 |  |  | 88% | 114 |
| mailbox | 12 | 6 / 6 |  |  | 67% | 36 ⚠ thin |
| height difference | 10 | 7 / 3 |  |  | 40% | 74 ⚠ thin |
| stairs | 10 | 4 / 6 |  |  | 30% | 35 ⚠ thin |

### Obstacle, test_heldout (identical rows), L seed 42 - G seed 42, by severity

| Severity | n | incorrect | AUC, L | AUC, G | Δ [95% CI] | largest one-deployment share |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,006 | 890 | 0.895 | 0.868 | +0.027 [+0.002, +0.054] | 70% |
| 2 | 335 | 158 | 0.880 | 0.870 | +0.010 [-0.014, +0.034] | 52% |
| 3 | 421 | 136 | 0.843 | 0.811 | +0.033 [+0.006, +0.061] | 54% |
| (none) | 50 | 41 | 0.791 | 0.829 | -0.038 [-0.143, +0.082] | 78% |

### Obstacle, test_heldout (identical rows), L seed 42 - G seed 42, by tag

| Tag | n | incorrect | AUC, L | AUC, G | Δ [95% CI] | largest one-deployment share |
|---|---:|---:|---:|---:|---:|---:|
| pole | 439 | 355 | 0.939 | 0.927 | +0.012 [-0.009, +0.038] | 49% |
| trash/recycling can | 286 | 89 | 0.942 | 0.939 | +0.003 [-0.011, +0.020] | 71% |
| parked car | 164 | 98 | 0.833 | 0.767 | +0.066 [+0.022, +0.115] | 63% |
| vegetation | 156 | 87 | 0.905 | 0.833 | +0.072 [+0.019, +0.124] | 57% |
| (none) | 154 | 116 | 0.845 | 0.856 | -0.011 [-0.067, +0.044] | 66% |
| sign | 139 | 124 | 0.820 | 0.822 | -0.002 [-0.088, +0.083] | 75% |
| outdoor dining area | 128 | 122 |  |  |  | 100% |
| narrow | 75 | 35 | 0.799 | 0.763 | +0.036 [-0.021, +0.094] | 48% |
| parked bike | 60 | 57 |  |  |  | 100% |
| construction | 59 | 18 | 0.756 | 0.730 | +0.026 [-0.062, +0.120] | 51% |
| tree | 59 | 48 | 0.855 | 0.874 | -0.019 [-0.076, +0.028] | 66% |
| stairs | 47 | 21 | 0.372 | 0.397 | -0.026 [-0.134, +0.064] | 83% |
| litter/garbage | 43 | 13 | 0.846 | 0.810 | +0.036 [-0.081, +0.165] | 65% |
| fire hydrant | 37 | 34 |  |  |  | 46% |
| parked scooter/motorcycle | 37 | 37 |  |  |  | 100% |
| mailbox | 24 | 13 |  |  |  | 62% |
| height difference | 13 | 12 |  |  |  | 92% |
| garage entrance | 1 | 1 |  |  |  | 100% |

## SurfaceProblem

### SurfaceProblem, label-level (L) seed 42, own test, by severity

| Severity | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,109 | 584 / 525 | 0.906 [0.887, 0.924] | 0.837 | 25% | 5,042 |
| 2 | 658 | 387 / 271 | 0.896 [0.871, 0.920] | 0.833 | 25% | 2,964 |
| 3 | 366 | 231 / 135 | 0.908 [0.874, 0.937] | 0.844 | 25% | 1,849 |
| (none) | 122 | 54 / 68 | 0.870 [0.798, 0.930] | 0.803 | 25% | 645 |

### SurfaceProblem, label-level (L) seed 42, own test, by tag

| Tag | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| cracks | 668 | 491 / 177 | 0.893 [0.861, 0.920] | 0.850 | 26% | 2,991 |
| grass | 545 | 384 / 161 | 0.886 [0.856, 0.916] | 0.835 | 31% | 2,591 |
| bumpy | 456 | 260 / 196 | 0.909 [0.881, 0.936] | 0.842 | 28% | 1,943 |
| (none) | 331 | 107 / 224 | 0.910 [0.870, 0.944] | 0.873 | 37% | 1,528 |
| uneven/slanted | 325 | 230 / 95 | 0.854 [0.808, 0.899] | 0.803 | 28% | 1,577 |
| narrow sidewalk | 224 | 120 / 104 | 0.852 [0.799, 0.901] | 0.768 | 22% | 1,162 |
| utility panel | 185 | 68 / 117 | 0.948 [0.908, 0.979] | 0.908 | 62% | 902 |
| height difference | 150 | 128 / 22 | 0.952 [0.916, 0.981] | 0.880 | 31% | 792 |
| very broken | 124 | 90 / 34 | 0.875 [0.796, 0.943] | 0.863 | 21% | 610 |
| brick/cobblestone | 79 | 27 / 52 | 0.886 [0.806, 0.955] | 0.823 | 53% | 348 |
| sand/gravel | 66 | 37 / 29 | 0.886 [0.799, 0.955] | 0.788 | 21% | 289 |
| construction | 17 | 13 / 4 |  |  | 41% | 45 ⚠ thin |
| debris | 13 | 7 / 6 |  |  | 31% | 67 ⚠ thin |
| rail/tram track | 7 | 4 / 3 |  |  | 43% | 25 ⚠ thin |

### SurfaceProblem, grouped (G) seed 42, own test, by severity

| Severity | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,107 | 590 / 517 | 0.902 [0.884, 0.922] | 0.833 | 25% | 5,050 |
| 2 | 647 | 384 / 263 | 0.884 [0.853, 0.911] | 0.832 | 25% | 2,959 |
| 3 | 378 | 233 / 145 | 0.899 [0.864, 0.930] | 0.847 | 25% | 1,833 |
| (none) | 123 | 49 / 74 | 0.868 [0.802, 0.925] | 0.789 | 27% | 658 |

### SurfaceProblem, grouped (G) seed 42, own test, by tag

| Tag | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| cracks | 662 | 501 / 161 | 0.889 [0.856, 0.920] | 0.852 | 27% | 3,031 |
| grass | 528 | 375 / 153 | 0.881 [0.844, 0.913] | 0.833 | 31% | 2,636 |
| bumpy | 437 | 263 / 174 | 0.906 [0.880, 0.933] | 0.831 | 30% | 1,982 |
| (none) | 379 | 116 / 263 | 0.897 [0.857, 0.933] | 0.863 | 30% | 1,490 |
| uneven/slanted | 328 | 231 / 97 | 0.859 [0.812, 0.900] | 0.829 | 28% | 1,574 |
| narrow sidewalk | 217 | 117 / 100 | 0.843 [0.788, 0.894] | 0.765 | 22% | 1,160 |
| height difference | 163 | 131 / 32 | 0.954 [0.916, 0.983] | 0.914 | 21% | 770 |
| utility panel | 162 | 64 / 98 | 0.915 [0.860, 0.958] | 0.877 | 62% | 904 |
| very broken | 113 | 83 / 30 | 0.886 [0.798, 0.947] | 0.850 | 25% | 625 |
| brick/cobblestone | 77 | 26 / 51 | 0.884 [0.793, 0.952] | 0.779 | 53% | 337 |
| sand/gravel | 65 | 36 / 29 | 0.891 [0.805, 0.957] | 0.800 | 22% | 284 |
| construction | 19 | 14 / 5 |  |  | 37% | 44 ⚠ thin |
| debris | 14 | 8 / 6 |  |  | 36% | 66 ⚠ thin |
| rail/tram track | 5 | 2 / 3 |  |  | 40% | 25 ⚠ thin |

### SurfaceProblem, test_heldout (identical rows), L seed 42 - G seed 42, by severity

| Severity | n | incorrect | AUC, L | AUC, G | Δ [95% CI] | largest one-deployment share |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 574 | 337 | 0.712 | 0.701 | +0.011 [-0.019, +0.041] | 49% |
| 2 | 174 | 79 | 0.712 | 0.672 | +0.040 [-0.008, +0.089] | 40% |
| 3 | 74 | 43 | 0.821 | 0.823 | -0.002 [-0.074, +0.070] | 45% |
| (none) | 25 | 17 |  |  |  | 36% |

### SurfaceProblem, test_heldout (identical rows), L seed 42 - G seed 42, by tag

| Tag | n | incorrect | AUC, L | AUC, G | Δ [95% CI] | largest one-deployment share |
|---|---:|---:|---:|---:|---:|---:|
| brick/cobblestone | 288 | 191 | 0.613 | 0.540 | +0.073 [+0.008, +0.133] | 93% |
| narrow sidewalk | 148 | 120 | 0.675 | 0.696 | -0.020 [-0.100, +0.056] | 59% |
| cracks | 113 | 28 | 0.881 | 0.901 | -0.020 [-0.076, +0.032] | 85% |
| uneven/slanted | 94 | 38 | 0.670 | 0.704 | -0.035 [-0.098, +0.031] | 36% |
| sand/gravel | 80 | 39 | 0.558 | 0.615 | -0.057 [-0.160, +0.046] | 78% |
| utility panel | 68 | 32 | 0.557 | 0.458 | +0.099 [-0.001, +0.191] | 56% |
| bumpy | 63 | 13 | 0.852 | 0.726 | +0.126 [+0.016, +0.266] | 51% |
| grass | 57 | 17 | 0.785 | 0.803 | -0.018 [-0.129, +0.099] | 70% |
| height difference | 31 | 16 | 0.954 | 0.929 | +0.025 [-0.059, +0.149] | 65% |
| debris | 29 | 5 |  |  |  | 93% |
| very broken | 21 | 8 |  |  |  | 62% |
| (none) | 20 | 12 |  |  |  | 65% |
| rail/tram track | 20 | 9 |  |  |  | 65% |
| construction | 6 | 5 |  |  |  | 100% |

## Crosswalk

### Crosswalk, label-level (L) seed 42, own test, by severity

| Severity | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 292 | 227 / 65 | 0.965 [0.930, 0.988] | 0.959 | 38% | 1,389 |
| 2 | 44 | 9 / 35 | 0.956 [0.882, 1.000] | 0.909 | 20% | 191 |
| 3 | 81 | 1 / 80 |  | 0.975 | 22% | 371 |
| (none) | 28 | 10 / 18 |  |  | 25% | 138 |

### Crosswalk, label-level (L) seed 42, own test, by tag

| Tag | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| (none) | 334 | 197 / 137 | 0.984 [0.967, 0.996] | 0.964 | 32% | 1,537 |
| paint fading | 69 | 37 / 32 | 0.969 [0.895, 1.000] | 0.971 | 22% | 356 |
| broken surface | 13 | 8 / 5 |  |  | 46% | 61 ⚠ thin |
| very long crossing | 13 | 5 / 8 |  |  | 31% | 67 ⚠ thin |
| uneven surface | 12 | 4 / 8 |  |  | 25% | 68 ⚠ thin |
| no pedestrian priority | 10 | 2 / 8 |  |  | 40% | 32 ⚠ thin |
| bumpy | 9 | 5 / 4 |  |  | 22% | 64 ⚠ thin |
| brick/cobblestone | 8 | 1 / 7 |  |  | 62% | 47 ⚠ thin |
| too close to traffic | 4 | 4 / 0 |  |  | 75% | 21 ⚠ thin |
| rail/tram track | 3 | 1 / 2 |  |  | 33% | 10 ⚠ thin |

### Crosswalk, grouped (G) seed 42, own test, by severity

| Severity | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 287 | 228 / 59 | 0.969 [0.940, 0.992] | 0.951 | 43% | 1,394 |
| 2 | 49 | 10 / 39 | 0.941 [0.863, 1.000] | 0.939 | 24% | 187 |
| 3 | 79 | 1 / 78 |  | 0.975 | 23% | 369 |
| (none) | 30 | 8 / 22 | 1.000 [1.000, 1.000] | 1.000 | 23% | 139 |

### Crosswalk, grouped (G) seed 42, own test, by tag

| Tag | n | correct / incorrect | AUC [95% CI] | accuracy at 0.5 | largest one-deployment share | training rows |
|---|---:|---:|---:|---:|---:|---:|
| (none) | 324 | 199 / 125 | 0.988 [0.973, 0.998] | 0.966 | 37% | 1,557 |
| paint fading | 78 | 34 / 44 | 0.965 [0.901, 1.000] | 0.949 | 27% | 339 |
| uneven surface | 17 | 4 / 13 |  |  | 29% | 64 ⚠ thin |
| bumpy | 15 | 7 / 8 |  |  | 47% | 58 ⚠ thin |
| broken surface | 14 | 10 / 4 |  |  | 43% | 58 ⚠ thin |
| very long crossing | 12 | 4 / 8 |  |  | 33% | 68 ⚠ thin |
| no pedestrian priority | 10 | 2 / 8 |  |  | 40% | 33 ⚠ thin |
| brick/cobblestone | 5 | 1 / 4 |  |  | 40% | 48 ⚠ thin |
| too close to traffic | 4 | 4 / 0 |  |  | 100% | 20 ⚠ thin |
| rail/tram track | 3 | 1 / 2 |  |  | 33% | 10 ⚠ thin |

### Crosswalk, test_heldout (identical rows), L seed 42 - G seed 42, by severity

| Severity | n | incorrect | AUC, L | AUC, G | Δ [95% CI] | largest one-deployment share |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 69 | 13 | 0.817 | 0.782 | +0.036 [-0.103, +0.158] | 52% |
| 2 | 47 | 42 |  |  |  | 91% |
| 3 | 17 | 13 |  |  |  | 65% |
| (none) | 5 | 5 |  |  |  | 100% |

### Crosswalk, test_heldout (identical rows), L seed 42 - G seed 42, by tag

| Tag | n | incorrect | AUC, L | AUC, G | Δ [95% CI] | largest one-deployment share |
|---|---:|---:|---:|---:|---:|---:|
| paint fading | 66 | 50 | 0.959 | 0.944 | +0.015 [-0.004, +0.048] | 77% |
| (none) | 55 | 15 | 0.865 | 0.817 | +0.048 [-0.091, +0.190] | 58% |
| broken surface | 12 | 6 |  |  |  | 58% |
| rail/tram track | 6 | 1 |  |  |  | 100% |
| brick/cobblestone | 5 | 2 |  |  |  | 80% |
| no pedestrian priority | 5 | 5 |  |  |  | 100% |
| uneven surface | 4 | 2 |  |  |  | 50% |
| bumpy | 2 | 2 |  |  |  | 50% |
| very long crossing | 1 | 0 |  |  |  | 100% |
