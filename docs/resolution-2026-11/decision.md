# Decision (pre-registered rule, docs/resolution-2026-11.md)

**Recommendation: keep 224 px (no arm met the rule).**

## 448 px against the in-env 224 px rerun: NO WIN

Reasons: 0 of 3 target types win (needs 2).

| type | role | seeds (arm/224) | D within-city held-out [95%] | seeds above the 224 mean | Δ test AUC, seed mean [95%] | mean Δ held-out AUC | D within-city test [95%] | verdict |
|---|---|---|---|---|---|---|---|---|
| Obstacle | target | 5/5 | +0.008 [-0.013, +0.030] | 3 of 5 | +0.004 [-0.002, +0.010] | +0.010 | +0.001 [-0.008, +0.010] | NO GAIN |
| SurfaceProblem | target | 5/5 | -0.036 [-0.072, +0.000] | 1 of 5 | +0.007 [+0.000, +0.013] | -0.007 | +0.011 [-0.001, +0.023] | NO GAIN |
| NoCurbRamp | target | 5/5 | -0.004 [-0.021, +0.013] | 3 of 5 | +0.002 [-0.003, +0.006] | -0.006 | +0.001 [-0.008, +0.010] | NO GAIN |
| CurbRamp | guard | 5/5 | +0.037 [+0.009, +0.065] | 5 of 5 | +0.002 [-0.003, +0.008] | +0.017 | +0.002 [-0.003, +0.007] | pass |
| Crosswalk | texture guard | 5/5 | -0.001 [-0.016, +0.015] | 3 of 5 | +0.001 [-0.008, +0.009] | +0.001 | -0.002 [-0.010, +0.006] | descriptive |

Texture slices (harm screen at 99%: a slice falls when its interval lies wholly below zero):

| type | slice | split | n | train n | D [99%] | evaluable | falls |
|---|---|---|---|---|---|---|---|
| SurfaceProblem | brick/cobblestone | test | 77 | 337 | -0.008 [-0.089, +0.073] | yes | no |
| SurfaceProblem | brick/cobblestone | test_heldout | 288 | 337 | -0.080 [-0.179, +0.019] | yes | no |
| CurbRamp | missing tactile warning | test | 303 | 1482 | +0.009 [-0.017, +0.035] | yes | no |
| CurbRamp | missing tactile warning | test_heldout | 141 | 1482 | +0.026 [-0.014, +0.067] | yes | no |
| Crosswalk | paint fading | test | 78 | 339 | +0.000 [-0.018, +0.019] | yes | no |
| Crosswalk | paint fading | test_heldout | 66 | 339 | +0.004 [-0.053, +0.060] | yes | no |
