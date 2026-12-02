# Slices: type x severity and type x tag (seed means, arm − 224)

Every slice with its training rows; `thin` = under 100 training rows. D and its interval as the primary endpoint's (seed variance plus panorama bootstrap), on the slice's pooled AUC; blank under 30 rows or 8 of a class. Not corrected for the number of slices. Texture slices are marked; only they enter the rule.

| type | arm | by | slice | split | train n | thin | n | AUC 224 | AUC arm | D [95%] | seeds above |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Crosswalk | 448 | severity | (none) | test | 139 |  | 30 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0 of 5 |
| Crosswalk | 448 | severity | 1 | test | 1394 |  | 287 | 0.955 | 0.956 | +0.002 [-0.021, +0.024] | 2 of 5 |
| Crosswalk | 448 | severity | 2 | test | 187 |  | 49 | 0.955 | 0.951 | -0.004 [-0.021, +0.014] | 2 of 5 |
| Crosswalk | 448 | severity | 3 | test | 369 |  |  |  |  |  |  |
| Crosswalk | 448 | severity | (none) | test_heldout | 139 |  |  |  |  |  |  |
| Crosswalk | 448 | severity | 1 | test_heldout | 1394 |  | 69 | 0.864 | 0.853 | -0.010 [-0.068, +0.047] | 2 of 5 |
| Crosswalk | 448 | severity | 2 | test_heldout | 187 |  |  |  |  |  |  |
| Crosswalk | 448 | severity | 3 | test_heldout | 369 |  |  |  |  |  |  |
| Crosswalk | 448 | tag | (none) | test | 1557 |  | 324 | 0.984 | 0.984 | +0.000 [-0.008, +0.009] | 2 of 5 |
| Crosswalk | 448 | tag | brick/cobblestone | test | 48 | yes |  |  |  |  |  |
| Crosswalk | 448 | tag | broken surface | test | 58 | yes |  |  |  |  |  |
| Crosswalk | 448 | tag | bumpy | test | 58 | yes |  |  |  |  |  |
| Crosswalk | 448 | tag | no pedestrian priority | test | 33 | yes |  |  |  |  |  |
| Crosswalk | 448 | tag | paint fading (texture) | test | 339 |  | 78 | 0.960 | 0.960 | +0.000 [-0.014, +0.014] | 3 of 5 |
| Crosswalk | 448 | tag | rail/tram track | test | 10 | yes |  |  |  |  |  |
| Crosswalk | 448 | tag | too close to traffic | test | 20 | yes |  |  |  |  |  |
| Crosswalk | 448 | tag | uneven surface | test | 64 | yes |  |  |  |  |  |
| Crosswalk | 448 | tag | very long crossing | test | 68 | yes |  |  |  |  |  |
| Crosswalk | 448 | tag | (none) | test_heldout | 1557 |  | 55 | 0.909 | 0.894 | -0.015 [-0.075, +0.045] | 1 of 5 |
| Crosswalk | 448 | tag | brick/cobblestone | test_heldout | 48 | yes |  |  |  |  |  |
| Crosswalk | 448 | tag | broken surface | test_heldout | 58 | yes |  |  |  |  |  |
| Crosswalk | 448 | tag | bumpy | test_heldout | 58 | yes |  |  |  |  |  |
| Crosswalk | 448 | tag | no pedestrian priority | test_heldout | 33 | yes |  |  |  |  |  |
| Crosswalk | 448 | tag | paint fading (texture) | test_heldout | 339 |  | 66 | 0.949 | 0.952 | +0.004 [-0.037, +0.044] | 2 of 5 |
| Crosswalk | 448 | tag | rail/tram track | test_heldout | 10 | yes |  |  |  |  |  |
| Crosswalk | 448 | tag | uneven surface | test_heldout | 64 | yes |  |  |  |  |  |
| Crosswalk | 448 | tag | very long crossing | test_heldout | 68 | yes |  |  |  |  |  |
| CurbRamp | 448 | severity | (none) | test | 454 |  | 101 | 0.985 | 0.986 | +0.001 [-0.010, +0.011] | 3 of 5 |
| CurbRamp | 448 | severity | 1 | test | 5083 |  | 1080 | 0.966 | 0.967 | +0.000 [-0.005, +0.006] | 3 of 5 |
| CurbRamp | 448 | severity | 2 | test | 837 |  | 196 | 0.932 | 0.941 | +0.009 [-0.012, +0.030] | 3 of 5 |
| CurbRamp | 448 | severity | 3 | test | 551 |  | 102 | 0.909 | 0.932 | +0.023 [-0.022, +0.068] | 5 of 5 |
| CurbRamp | 448 | severity | (none) | test_heldout | 454 |  |  |  |  |  |  |
| CurbRamp | 448 | severity | 1 | test_heldout | 5083 |  | 444 | 0.908 | 0.920 | +0.012 [-0.001, +0.024] | 5 of 5 |
| CurbRamp | 448 | severity | 2 | test_heldout | 837 |  | 55 | 0.879 | 0.917 | +0.038 [-0.011, +0.088] | 5 of 5 |
| CurbRamp | 448 | severity | 3 | test_heldout | 551 |  |  |  |  |  |  |
| CurbRamp | 448 | tag | (none) | test | 3933 |  | 862 | 0.969 | 0.971 | +0.002 [-0.002, +0.006] | 4 of 5 |
| CurbRamp | 448 | tag | debris / pooled water | test | 74 | yes |  |  |  |  |  |
| CurbRamp | 448 | tag | missing tactile warning (texture) | test | 1482 |  | 303 | 0.924 | 0.933 | +0.009 [-0.010, +0.028] | 4 of 5 |
| CurbRamp | 448 | tag | narrow | test | 451 |  | 95 | 0.918 | 0.938 | +0.020 [-0.012, +0.051] | 4 of 5 |
| CurbRamp | 448 | tag | not aligned with crosswalk | test | 35 | yes |  |  |  |  |  |
| CurbRamp | 448 | tag | not enough landing space | test | 348 |  | 69 | 0.953 | 0.973 | +0.020 [-0.010, +0.050] | 5 of 5 |
| CurbRamp | 448 | tag | not level with street | test | 513 |  | 123 | 0.937 | 0.931 | -0.006 [-0.029, +0.016] | 2 of 5 |
| CurbRamp | 448 | tag | parallel lines | test | 14 | yes |  |  |  |  |  |
| CurbRamp | 448 | tag | points into traffic | test | 770 |  | 156 | 0.985 | 0.981 | -0.004 [-0.014, +0.005] | 1 of 5 |
| CurbRamp | 448 | tag | steep | test | 226 |  | 50 | 0.958 | 0.945 | -0.013 [-0.037, +0.011] | 0 of 5 |
| CurbRamp | 448 | tag | surface problem | test | 351 |  | 79 | 0.916 | 0.920 | +0.003 [-0.032, +0.039] | 2 of 5 |
| CurbRamp | 448 | tag | (none) | test_heldout | 3933 |  | 329 | 0.919 | 0.940 | +0.021 [+0.002, +0.041] | 5 of 5 |
| CurbRamp | 448 | tag | debris / pooled water | test_heldout | 74 | yes |  |  |  |  |  |
| CurbRamp | 448 | tag | missing tactile warning (texture) | test_heldout | 1482 |  | 141 | 0.830 | 0.857 | +0.026 [-0.005, +0.057] | 5 of 5 |
| CurbRamp | 448 | tag | narrow | test_heldout | 451 |  |  |  |  |  |  |
| CurbRamp | 448 | tag | not enough landing space | test_heldout | 348 |  |  |  |  |  |  |
| CurbRamp | 448 | tag | not level with street | test_heldout | 513 |  |  |  |  |  |  |
| CurbRamp | 448 | tag | points into traffic | test_heldout | 770 |  | 73 | 0.940 | 0.945 | +0.004 [-0.015, +0.024] | 3 of 5 |
| CurbRamp | 448 | tag | steep | test_heldout | 226 |  |  |  |  |  |  |
| CurbRamp | 448 | tag | surface problem | test_heldout | 351 |  |  |  |  |  |  |
| NoCurbRamp | 448 | severity | (none) | test | 691 |  | 139 | 0.923 | 0.922 | -0.000 [-0.023, +0.022] | 3 of 5 |
| NoCurbRamp | 448 | severity | 1 | test | 1839 |  | 340 | 0.895 | 0.900 | +0.006 [-0.011, +0.022] | 4 of 5 |
| NoCurbRamp | 448 | severity | 2 | test | 3595 |  | 743 | 0.923 | 0.924 | +0.001 [-0.009, +0.011] | 3 of 5 |
| NoCurbRamp | 448 | severity | 3 | test | 6074 |  | 1391 | 0.940 | 0.942 | +0.002 [-0.003, +0.006] | 4 of 5 |
| NoCurbRamp | 448 | severity | (none) | test_heldout | 691 |  |  |  |  |  |  |
| NoCurbRamp | 448 | severity | 1 | test_heldout | 1839 |  | 149 | 0.876 | 0.845 | -0.031 [-0.105, +0.043] | 1 of 5 |
| NoCurbRamp | 448 | severity | 2 | test_heldout | 3595 |  | 158 | 0.881 | 0.862 | -0.019 [-0.052, +0.015] | 1 of 5 |
| NoCurbRamp | 448 | severity | 3 | test_heldout | 6074 |  | 418 | 0.895 | 0.889 | -0.006 [-0.031, +0.019] | 2 of 5 |
| NoCurbRamp | 448 | tag | (none) | test | 4631 |  | 979 | 0.943 | 0.942 | -0.001 [-0.008, +0.006] | 2 of 5 |
| NoCurbRamp | 448 | tag | alternate route present | test | 2300 |  | 478 | 0.882 | 0.888 | +0.006 [-0.006, +0.019] | 5 of 5 |
| NoCurbRamp | 448 | tag | no alternate route | test | 4670 |  | 1032 | 0.942 | 0.944 | +0.002 [-0.005, +0.009] | 5 of 5 |
| NoCurbRamp | 448 | tag | unclear if needed | test | 860 |  | 181 | 0.831 | 0.847 | +0.016 [-0.011, +0.042] | 5 of 5 |
| NoCurbRamp | 448 | tag | (none) | test_heldout | 4631 |  | 125 | 0.907 | 0.900 | -0.007 [-0.041, +0.028] | 3 of 5 |
| NoCurbRamp | 448 | tag | alternate route present | test_heldout | 2300 |  | 209 | 0.899 | 0.867 | -0.033 [-0.070, +0.004] | 0 of 5 |
| NoCurbRamp | 448 | tag | no alternate route | test_heldout | 4670 |  | 348 | 0.895 | 0.905 | +0.011 [-0.019, +0.041] | 4 of 5 |
| NoCurbRamp | 448 | tag | unclear if needed | test_heldout | 860 |  | 73 | 0.914 | 0.925 | +0.011 [-0.022, +0.045] | 4 of 5 |
| Obstacle | 448 | severity | (none) | test | 669 |  | 143 | 0.842 | 0.846 | +0.003 [-0.033, +0.040] | 3 of 5 |
| Obstacle | 448 | severity | 1 | test | 3142 |  | 679 | 0.873 | 0.875 | +0.002 [-0.010, +0.014] | 3 of 5 |
| Obstacle | 448 | severity | 2 | test | 2844 |  | 641 | 0.859 | 0.865 | +0.006 [-0.006, +0.017] | 4 of 5 |
| Obstacle | 448 | severity | 3 | test | 3899 |  | 803 | 0.902 | 0.904 | +0.002 [-0.011, +0.015] | 4 of 5 |
| Obstacle | 448 | severity | (none) | test_heldout | 669 |  | 50 | 0.795 | 0.824 | +0.030 [-0.054, +0.114] | 5 of 5 |
| Obstacle | 448 | severity | 1 | test_heldout | 3142 |  | 1006 | 0.862 | 0.863 | +0.000 [-0.023, +0.023] | 2 of 5 |
| Obstacle | 448 | severity | 2 | test_heldout | 2844 |  | 335 | 0.851 | 0.847 | -0.004 [-0.023, +0.016] | 1 of 5 |
| Obstacle | 448 | severity | 3 | test_heldout | 3899 |  | 421 | 0.794 | 0.809 | +0.015 [-0.004, +0.034] | 5 of 5 |
| Obstacle | 448 | tag | (none) | test | 1933 |  | 358 | 0.886 | 0.889 | +0.003 [-0.012, +0.018] | 3 of 5 |
| Obstacle | 448 | tag | construction | test | 416 |  | 99 | 0.800 | 0.814 | +0.014 [-0.033, +0.062] | 4 of 5 |
| Obstacle | 448 | tag | fire hydrant | test | 354 |  | 82 | 0.888 | 0.899 | +0.011 [-0.027, +0.049] | 4 of 5 |
| Obstacle | 448 | tag | garage entrance | test | 95 | yes |  |  |  |  |  |
| Obstacle | 448 | tag | height difference | test | 74 | yes |  |  |  |  |  |
| Obstacle | 448 | tag | litter/garbage | test | 235 |  | 39 | 0.904 | 0.920 | +0.016 [-0.023, +0.054] | 3 of 5 |
| Obstacle | 448 | tag | mailbox | test | 36 | yes |  |  |  |  |  |
| Obstacle | 448 | tag | narrow | test | 908 |  | 204 | 0.882 | 0.890 | +0.009 [-0.015, +0.032] | 4 of 5 |
| Obstacle | 448 | tag | parked bike | test | 191 |  | 41 | 0.965 | 0.946 | -0.020 [-0.052, +0.012] | 0 of 5 |
| Obstacle | 448 | tag | parked car | test | 1293 |  | 286 | 0.859 | 0.865 | +0.006 [-0.016, +0.028] | 4 of 5 |
| Obstacle | 448 | tag | parked scooter/motorcycle | test | 527 |  | 105 | 0.905 | 0.885 | -0.020 [-0.071, +0.031] | 2 of 5 |
| Obstacle | 448 | tag | pole | test | 2087 |  | 468 | 0.867 | 0.878 | +0.011 [-0.004, +0.025] | 5 of 5 |
| Obstacle | 448 | tag | sign | test | 486 |  | 99 | 0.929 | 0.924 | -0.005 [-0.032, +0.021] | 2 of 5 |
| Obstacle | 448 | tag | stairs (watch) | test | 35 | yes |  |  |  |  |  |
| Obstacle | 448 | tag | street vendor | test | 114 |  |  |  |  |  |  |
| Obstacle | 448 | tag | trash/recycling can | test | 1046 |  | 236 | 0.935 | 0.928 | -0.007 [-0.025, +0.012] | 1 of 5 |
| Obstacle | 448 | tag | tree | test | 854 |  | 204 | 0.903 | 0.900 | -0.004 [-0.022, +0.015] | 1 of 5 |
| Obstacle | 448 | tag | utility cabinet | test | 223 |  |  |  |  |  |  |
| Obstacle | 448 | tag | vegetation | test | 1136 |  | 230 | 0.837 | 0.840 | +0.003 [-0.020, +0.025] | 4 of 5 |
| Obstacle | 448 | tag | (none) | test_heldout | 1933 |  | 154 | 0.804 | 0.821 | +0.016 [-0.033, +0.066] | 3 of 5 |
| Obstacle | 448 | tag | construction | test_heldout | 416 |  | 59 | 0.707 | 0.738 | +0.030 [-0.043, +0.103] | 3 of 5 |
| Obstacle | 448 | tag | fire hydrant | test_heldout | 354 |  |  |  |  |  |  |
| Obstacle | 448 | tag | garage entrance | test_heldout | 95 | yes |  |  |  |  |  |
| Obstacle | 448 | tag | height difference | test_heldout | 74 | yes |  |  |  |  |  |
| Obstacle | 448 | tag | litter/garbage | test_heldout | 235 |  | 43 | 0.789 | 0.819 | +0.031 [-0.065, +0.127] | 4 of 5 |
| Obstacle | 448 | tag | mailbox | test_heldout | 36 | yes |  |  |  |  |  |
| Obstacle | 448 | tag | narrow | test_heldout | 908 |  | 75 | 0.721 | 0.704 | -0.017 [-0.069, +0.034] | 1 of 5 |
| Obstacle | 448 | tag | outdoor dining area | test_heldout | 1 | yes |  |  |  |  |  |
| Obstacle | 448 | tag | parked bike | test_heldout | 191 |  |  |  |  |  |  |
| Obstacle | 448 | tag | parked car | test_heldout | 1293 |  | 164 | 0.780 | 0.787 | +0.007 [-0.043, +0.058] | 3 of 5 |
| Obstacle | 448 | tag | parked scooter/motorcycle | test_heldout | 527 |  |  |  |  |  |  |
| Obstacle | 448 | tag | pole | test_heldout | 2087 |  | 439 | 0.920 | 0.930 | +0.011 [-0.016, +0.037] | 4 of 5 |
| Obstacle | 448 | tag | sign | test_heldout | 486 |  | 139 | 0.802 | 0.741 | -0.062 [-0.167, +0.043] | 0 of 5 |
| Obstacle | 448 | tag | stairs (watch) | test_heldout | 35 | yes | 47 | 0.335 | 0.344 | +0.009 [-0.092, +0.111] | 3 of 5 |
| Obstacle | 448 | tag | trash/recycling can | test_heldout | 1046 |  | 286 | 0.958 | 0.966 | +0.008 [-0.008, +0.024] | 4 of 5 |
| Obstacle | 448 | tag | tree | test_heldout | 854 |  | 59 | 0.880 | 0.879 | -0.001 [-0.062, +0.060] | 2 of 5 |
| Obstacle | 448 | tag | vegetation | test_heldout | 1136 |  | 156 | 0.849 | 0.861 | +0.012 [-0.029, +0.053] | 4 of 5 |
| SurfaceProblem | 448 | severity | (none) | test | 658 |  | 123 | 0.868 | 0.900 | +0.032 [+0.000, +0.064] | 5 of 5 |
| SurfaceProblem | 448 | severity | 1 | test | 5050 |  | 1107 | 0.899 | 0.908 | +0.009 [-0.002, +0.020] | 4 of 5 |
| SurfaceProblem | 448 | severity | 2 | test | 2959 |  | 647 | 0.890 | 0.896 | +0.006 [-0.006, +0.018] | 5 of 5 |
| SurfaceProblem | 448 | severity | 3 | test | 1833 |  | 378 | 0.906 | 0.897 | -0.008 [-0.021, +0.004] | 0 of 5 |
| SurfaceProblem | 448 | severity | (none) | test_heldout | 658 |  |  |  |  |  |  |
| SurfaceProblem | 448 | severity | 1 | test_heldout | 5050 |  | 574 | 0.716 | 0.705 | -0.011 [-0.041, +0.019] | 1 of 5 |
| SurfaceProblem | 448 | severity | 2 | test_heldout | 2959 |  | 174 | 0.693 | 0.688 | -0.005 [-0.050, +0.040] | 2 of 5 |
| SurfaceProblem | 448 | severity | 3 | test_heldout | 1833 |  | 74 | 0.811 | 0.817 | +0.006 [-0.052, +0.064] | 3 of 5 |
| SurfaceProblem | 448 | tag | (none) | test | 1490 |  | 379 | 0.882 | 0.889 | +0.007 [-0.013, +0.027] | 4 of 5 |
| SurfaceProblem | 448 | tag | brick/cobblestone (texture) | test | 337 |  | 77 | 0.846 | 0.838 | -0.008 [-0.068, +0.051] | 2 of 5 |
| SurfaceProblem | 448 | tag | bumpy | test | 1982 |  | 437 | 0.902 | 0.899 | -0.003 [-0.019, +0.013] | 2 of 5 |
| SurfaceProblem | 448 | tag | construction | test | 44 | yes |  |  |  |  |  |
| SurfaceProblem | 448 | tag | cracks | test | 3031 |  | 662 | 0.893 | 0.912 | +0.018 [+0.002, +0.035] | 5 of 5 |
| SurfaceProblem | 448 | tag | debris | test | 66 | yes |  |  |  |  |  |
| SurfaceProblem | 448 | tag | grass | test | 2636 |  | 528 | 0.882 | 0.889 | +0.007 [-0.007, +0.021] | 4 of 5 |
| SurfaceProblem | 448 | tag | height difference | test | 770 |  | 163 | 0.937 | 0.943 | +0.005 [-0.017, +0.027] | 4 of 5 |
| SurfaceProblem | 448 | tag | narrow sidewalk | test | 1160 |  | 217 | 0.849 | 0.843 | -0.006 [-0.030, +0.017] | 1 of 5 |
| SurfaceProblem | 448 | tag | rail/tram track | test | 25 | yes |  |  |  |  |  |
| SurfaceProblem | 448 | tag | sand/gravel | test | 284 |  | 65 | 0.903 | 0.909 | +0.006 [-0.019, +0.031] | 4 of 5 |
| SurfaceProblem | 448 | tag | uneven/slanted | test | 1574 |  | 328 | 0.860 | 0.882 | +0.022 [+0.001, +0.042] | 5 of 5 |
| SurfaceProblem | 448 | tag | utility panel | test | 904 |  | 162 | 0.934 | 0.938 | +0.004 [-0.014, +0.021] | 3 of 5 |
| SurfaceProblem | 448 | tag | very broken | test | 625 |  | 113 | 0.918 | 0.908 | -0.010 [-0.042, +0.023] | 1 of 5 |
| SurfaceProblem | 448 | tag | (none) | test_heldout | 1490 |  |  |  |  |  |  |
| SurfaceProblem | 448 | tag | brick/cobblestone (texture) | test_heldout | 337 |  | 288 | 0.606 | 0.526 | -0.080 [-0.151, -0.009] | 0 of 5 |
| SurfaceProblem | 448 | tag | bumpy | test_heldout | 1982 |  | 63 | 0.732 | 0.722 | -0.011 [-0.114, +0.093] | 2 of 5 |
| SurfaceProblem | 448 | tag | construction | test_heldout | 44 | yes |  |  |  |  |  |
| SurfaceProblem | 448 | tag | cracks | test_heldout | 3031 |  | 113 | 0.856 | 0.863 | +0.007 [-0.030, +0.044] | 2 of 5 |
| SurfaceProblem | 448 | tag | debris | test_heldout | 66 | yes |  |  |  |  |  |
| SurfaceProblem | 448 | tag | grass | test_heldout | 2636 |  | 57 | 0.814 | 0.865 | +0.051 [-0.018, +0.120] | 5 of 5 |
| SurfaceProblem | 448 | tag | height difference | test_heldout | 770 |  | 31 | 0.969 | 0.928 | -0.041 [-0.102, +0.021] | 0 of 5 |
| SurfaceProblem | 448 | tag | narrow sidewalk | test_heldout | 1160 |  | 148 | 0.713 | 0.696 | -0.016 [-0.060, +0.027] | 1 of 5 |
| SurfaceProblem | 448 | tag | rail/tram track | test_heldout | 25 | yes |  |  |  |  |  |
| SurfaceProblem | 448 | tag | sand/gravel | test_heldout | 284 |  | 80 | 0.593 | 0.608 | +0.015 [-0.046, +0.075] | 4 of 5 |
| SurfaceProblem | 448 | tag | uneven/slanted | test_heldout | 1574 |  | 94 | 0.678 | 0.688 | +0.010 [-0.046, +0.066] | 3 of 5 |
| SurfaceProblem | 448 | tag | utility panel | test_heldout | 904 |  | 68 | 0.572 | 0.577 | +0.005 [-0.058, +0.069] | 4 of 5 |
| SurfaceProblem | 448 | tag | very broken | test_heldout | 625 |  |  |  |  |  |  |
