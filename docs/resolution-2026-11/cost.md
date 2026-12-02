# Cost: training and serving

Training: seconds per optimizer step over each run's last attempt (loading and per-epoch evaluation included), GPU-hours ≈ that rate × the run's steps, peak GPU memory from `training_run.json`.

| type | res | seed | GPUs | s / step | steps | GPU-hours | peak GPU GB | gradient checkpointing |
|---|---|---|---|---|---|---|---|---|
| Obstacle | 224 | 42 | NVIDIA L40, 46068 MiB | 0.93 | 8250 | 2.1 | 8.0 | no |
| Obstacle | 224 | 43 | NVIDIA A40, 46068 MiB | 1.40 | 8250 | 3.2 | 8.0 | no |
| Obstacle | 224 | 44 | NVIDIA L40, 46068 MiB | 0.98 | 8250 | 2.2 | 8.0 | no |
| Obstacle | 224 | 45 | NVIDIA A40, 46068 MiB | 1.38 | 8250 | 3.2 | 8.0 | no |
| Obstacle | 224 | 46 | NVIDIA A40, 46068 MiB | 1.40 | 8250 | 3.2 | 8.0 | no |
| Obstacle | 448 | 42 | NVIDIA A40, 46068 MiB | 5.95 | 8250 | 13.6 | 18.4 | no |
| Obstacle | 448 | 43 | NVIDIA A40, 46068 MiB | 6.12 | 8250 | 14.0 | 18.4 | no |
| Obstacle | 448 | 44 | NVIDIA A40, 46068 MiB | 5.96 | 8250 | 13.7 | 18.4 | no |
| Obstacle | 448 | 45 | NVIDIA A40, 46068 MiB | 5.96 | 8250 | 13.7 | 18.4 | no |
| Obstacle | 448 | 46 | NVIDIA A40, 46068 MiB | 6.04 | 8250 | 13.8 | 18.4 | no |
| SurfaceProblem | 224 | 42 | NVIDIA A100 80GB PCIe, 81920 MiB | 1.29 | 8225 | 3.0 | 8.0 | no |
| SurfaceProblem | 224 | 43 | NVIDIA A40, 46068 MiB | 1.37 | 8225 | 3.1 | 8.0 | no |
| SurfaceProblem | 224 | 44 | NVIDIA A40, 46068 MiB | 1.37 | 8225 | 3.1 | 8.0 | no |
| SurfaceProblem | 224 | 45 | NVIDIA A40, 46068 MiB | 1.42 | 8225 | 3.2 | 8.0 | no |
| SurfaceProblem | 224 | 46 | NVIDIA A40, 46068 MiB | 1.41 | 8225 | 3.2 | 8.0 | no |
| SurfaceProblem | 448 | 42 | NVIDIA A40, 46068 MiB; NVIDIA H200, 143771 MiB | 5.95 | 8225 | 13.6 | 18.4 | no |
| SurfaceProblem | 448 | 43 | NVIDIA A40, 46068 MiB | 6.03 | 8225 | 13.8 | 18.4 | no |
| SurfaceProblem | 448 | 44 | NVIDIA A100 80GB PCIe, 81920 MiB; NVIDIA L40, 46068 MiB | 5.36 | 8225 | 12.2 | 18.4 | no |
| SurfaceProblem | 448 | 45 | NVIDIA L40S, 46068 MiB | 2.92 | 8225 | 6.7 | 18.4 | no |
| SurfaceProblem | 448 | 46 | NVIDIA A40, 46068 MiB | 6.25 | 8225 | 14.3 | 18.4 | no |
| NoCurbRamp | 224 | 42 | NVIDIA A40, 46068 MiB | 1.39 | 9550 | 3.7 | 8.0 | no |
| NoCurbRamp | 224 | 43 | NVIDIA A40, 46068 MiB | 1.38 | 9550 | 3.6 | 8.0 | no |
| NoCurbRamp | 224 | 44 | NVIDIA A40, 46068 MiB | 1.37 | 9550 | 3.6 | 8.0 | no |
| NoCurbRamp | 224 | 45 | NVIDIA A40, 46068 MiB | 1.40 | 9550 | 3.7 | 8.0 | no |
| NoCurbRamp | 224 | 46 | NVIDIA A40, 46068 MiB | 1.39 | 9550 | 3.7 | 8.0 | no |
| NoCurbRamp | 448 | 42 | NVIDIA A40, 46068 MiB; NVIDIA L40, 46068 MiB | 5.89 | 9550 | 15.6 | 18.4 | no |
| NoCurbRamp | 448 | 43 | NVIDIA A40, 46068 MiB | 5.96 | 9550 | 15.8 | 18.4 | no |
| NoCurbRamp | 448 | 44 | NVIDIA A100 80GB PCIe, 81920 MiB; NVIDIA A40, 46068 MiB | 5.07 | 9550 | 13.5 | 18.4 | no |
| NoCurbRamp | 448 | 45 | NVIDIA A40, 46068 MiB | 5.84 | 9550 | 15.5 | 18.4 | no |
| NoCurbRamp | 448 | 46 | NVIDIA A40, 46068 MiB | 5.94 | 9550 | 15.8 | 18.4 | no |
| CurbRamp | 224 | 42 | NVIDIA L40, 46068 MiB | 0.92 | 5425 | 1.4 | 8.0 | no |
| CurbRamp | 224 | 43 | NVIDIA A40, 46068 MiB | 1.38 | 5425 | 2.1 | 8.0 | no |
| CurbRamp | 224 | 44 | NVIDIA A40, 46068 MiB | 1.38 | 5425 | 2.1 | 8.0 | no |
| CurbRamp | 224 | 45 | NVIDIA A40, 46068 MiB | 1.42 | 5425 | 2.1 | 8.0 | no |
| CurbRamp | 224 | 46 | NVIDIA A40, 46068 MiB | 1.41 | 5425 | 2.1 | 8.0 | no |
| CurbRamp | 448 | 42 | NVIDIA A40, 46068 MiB | 5.99 | 5425 | 9.0 | 18.4 | no |
| CurbRamp | 448 | 43 | NVIDIA A40, 46068 MiB | 6.22 | 5425 | 9.4 | 18.4 | no |
| CurbRamp | 448 | 44 | NVIDIA A40, 46068 MiB | 6.15 | 5425 | 9.3 | 18.4 | no |
| CurbRamp | 448 | 45 | NVIDIA A40, 46068 MiB | 6.24 | 5425 | 9.4 | 18.4 | no |
| CurbRamp | 448 | 46 | NVIDIA A40, 46068 MiB | 6.03 | 5425 | 9.1 | 18.4 | no |
| Crosswalk | 224 | 42 | NVIDIA L40, 46068 MiB | 0.94 | 1650 | 0.4 | 8.0 | no |
| Crosswalk | 224 | 43 | NVIDIA A40, 46068 MiB | 1.43 | 1650 | 0.7 | 8.0 | no |
| Crosswalk | 224 | 44 | NVIDIA A40, 46068 MiB | 1.50 | 1650 | 0.7 | 8.0 | no |
| Crosswalk | 224 | 45 | NVIDIA A40, 46068 MiB | 1.50 | 1650 | 0.7 | 8.0 | no |
| Crosswalk | 224 | 46 | NVIDIA A40, 46068 MiB | 1.48 | 1650 | 0.7 | 8.0 | no |
| Crosswalk | 448 | 42 | NVIDIA L40, 46068 MiB | 3.62 | 1650 | 1.7 | 18.4 | no |
| Crosswalk | 448 | 43 | NVIDIA A40, 46068 MiB | 6.09 | 1650 | 2.8 | 18.4 | no |
| Crosswalk | 448 | 44 | NVIDIA A40, 46068 MiB | 5.88 | 1650 | 2.7 | 18.4 | no |
| Crosswalk | 448 | 45 | NVIDIA A40, 46068 MiB | 5.92 | 1650 | 2.7 | 18.4 | no |
| Crosswalk | 448 | 46 | NVIDIA A40, 46068 MiB | 5.95 | 1650 | 2.7 | 18.4 | no |

Serving: per-crop latency at batch 1 (the API's pattern; preprocessing included) and one nightly sweep at the actor's cap (800 labels per city, all types) across the cities listed. Descriptive: no latency threshold is pre-registered (docs, "Latency").

| device | res | ms per crop | crops per night (cap) | classifier hours per night |
|---|---|---|---|---|
| NVIDIA A40 | 224 | 24.9 | 51200 | 0.35 |
| NVIDIA A40 | 448 | 84.0 | 51200 | 1.20 |
| NVIDIA A40 | 518 | 102.4 | 51200 | 1.46 |
