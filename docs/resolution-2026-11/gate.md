# The 0.92 gate under `majority2` (descriptive)

Agree ('correct') and Disagree ('incorrect') coverage and precision at the gate, val-fitted uncapped map (`prior_rules.gate_rows`), seed means.

| type | res | split | verdict | seeds | coverage | precision | gated n |
|---|---|---|---|---|---|---|---|
| Crosswalk | 224 | test | correct | 5 | 0.876 | 0.998 | 221 |
| Crosswalk | 224 | test | incorrect | 5 | 0.316 | 1.000 (4 of 5 seeds) | 80 |
| Crosswalk | 224 | test_heldout | correct | 5 | 0.635 | 0.998 | 39 |
| Crosswalk | 224 | test_heldout | incorrect | 5 | 0.200 | 0.800 (4 of 5 seeds) | 28 |
| Crosswalk | 448 | test | correct | 5 | 0.913 | 0.997 | 234 |
| Crosswalk | 448 | test | incorrect | 5 | 0.519 | 1.000 | 118 |
| Crosswalk | 448 | test_heldout | correct | 5 | 0.745 | 0.997 | 48 |
| Crosswalk | 448 | test_heldout | incorrect | 5 | 0.477 | 0.679 | 46 |
| CurbRamp | 224 | test | correct | 5 | 0.823 | 0.996 | 641 |
| CurbRamp | 224 | test | incorrect | 5 | 0.000 |  | 0 |
| CurbRamp | 224 | test_heldout | correct | 5 | 0.714 | 0.996 | 167 |
| CurbRamp | 224 | test_heldout | incorrect | 5 | 0.000 |  | 0 |
| CurbRamp | 448 | test | correct | 5 | 0.852 | 0.996 | 669 |
| CurbRamp | 448 | test | incorrect | 5 | 0.040 | 0.954 (1 of 5 seeds) | 47 |
| CurbRamp | 448 | test_heldout | correct | 5 | 0.712 | 0.996 | 177 |
| CurbRamp | 448 | test_heldout | incorrect | 5 | 0.023 | 0.660 (1 of 5 seeds) | 12 |
| NoCurbRamp | 224 | test | correct | 5 | 0.740 | 0.985 | 989 |
| NoCurbRamp | 224 | test | incorrect | 5 | 0.000 |  | 0 |
| NoCurbRamp | 224 | test_heldout | correct | 5 | 0.729 | 0.968 | 283 |
| NoCurbRamp | 224 | test_heldout | incorrect | 5 | 0.000 |  | 0 |
| NoCurbRamp | 448 | test | correct | 5 | 0.655 | 0.986 | 881 |
| NoCurbRamp | 448 | test | incorrect | 5 | 0.000 |  | 0 |
| NoCurbRamp | 448 | test_heldout | correct | 5 | 0.657 | 0.971 | 255 |
| NoCurbRamp | 448 | test_heldout | incorrect | 5 | 0.000 |  | 0 |
| Obstacle | 224 | test | correct | 5 | 0.482 | 0.976 | 608 |
| Obstacle | 224 | test | incorrect | 5 | 0.000 |  | 0 |
| Obstacle | 224 | test_heldout | correct | 5 | 0.532 | 0.984 | 328 |
| Obstacle | 224 | test_heldout | incorrect | 5 | 0.000 |  | 0 |
| Obstacle | 448 | test | correct | 5 | 0.512 | 0.976 | 635 |
| Obstacle | 448 | test | incorrect | 5 | 0.000 |  | 0 |
| Obstacle | 448 | test_heldout | correct | 5 | 0.560 | 0.988 | 329 |
| Obstacle | 448 | test_heldout | incorrect | 5 | 0.000 |  | 0 |
| SurfaceProblem | 224 | test | correct | 5 | 0.567 | 0.983 | 669 |
| SurfaceProblem | 224 | test | incorrect | 5 | 0.000 |  | 0 |
| SurfaceProblem | 224 | test_heldout | correct | 5 | 0.384 | 0.956 | 132 |
| SurfaceProblem | 224 | test_heldout | incorrect | 5 | 0.000 |  | 0 |
| SurfaceProblem | 448 | test | correct | 5 | 0.617 | 0.983 | 732 |
| SurfaceProblem | 448 | test | incorrect | 5 | 0.000 |  | 0 |
| SurfaceProblem | 448 | test_heldout | correct | 5 | 0.435 | 0.965 | 135 |
| SurfaceProblem | 448 | test_heldout | incorrect | 5 | 0.000 |  | 0 |
