# Adaptive SPLIT-V on the RTX 5070

The new policy uses two per-clip quotas, latency-aware distillation, joint selection and packing metadata, exact-length graph replay and fused transformer operations. [Read the full report](SPLIT_V_Adaptive_5070.pdf).

| Batch | SPLIT-V ms/clip | RLT ms/clip | Mean time saved | Faster | Every repeat | Also passes accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.735 | 3.906 | 30.62% | 18/18 | 18/18 | 8/18 |
| 8 | 1.303 | 1.479 | 12.34% | 18/18 | 18/18 | 8/18 |
| 32 | 1.317 | 1.477 | 10.62% | 18/18 | 18/18 | 8/18 |
| 64 | 1.326 | 1.482 | 10.17% | 18/18 | 18/18 | 8/18 |

Model time includes selection through prediction, after pixel normalization. The saved percentage averages the reductions at 18 nominal targets. Positive gaps favor SPLIT-V. Accuracy passes when the paired pointwise 95% lower limit is at least zero. Realized tokens differ. The simultaneous bounds and prior-policy controls do not support a universal no-loss claim.

Across batches the policy won all 1,152 paired timings against optimized RLT. It met the pointwise accuracy requirement at 32 of 72 targets. No target met that requirement against RLT and both prior SPLIT-V controls together. At batch 64 the refitted policy lost 0.18, 0.25 and 0.36 accuracy points versus fixed compact SPLIT-V on UCF101, HMDB51 and SSv2 respectively.

The desktop was shared. All 51 primary load flags and 34 residual flags arose from missing windows. Substituting the 276 supplemental trials preserved all speed wins. Sparse process sampling cannot exclude contention.

## Full-set accuracy and realized tokens

| Batch | Dataset | SPLIT-V | RLT | Gap, pp | Paired 95% interval | Token change | Mean time saved |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | UCF101 | 94.454% | 94.222% | +0.23 | [-0.07, +0.54] | -10.63% | 31.82% |
| 1 | HMDB51 | 74.242% | 72.971% | +1.27 | [+0.94, +1.62] | -8.18% | 29.44% |
| 1 | SSv2 | 61.565% | 57.750% | +3.82 | [+3.61, +4.02] | -3.96% | 30.60% |
| 8 | UCF101 | 94.440% | 94.245% | +0.20 | [-0.10, +0.51] | -10.63% | 14.24% |
| 8 | HMDB51 | 74.251% | 72.982% | +1.27 | [+0.94, +1.62] | -8.18% | 12.98% |
| 8 | SSv2 | 61.575% | 57.759% | +3.82 | [+3.62, +4.02] | -3.96% | 7.88% |
| 32 | UCF101 | 94.450% | 94.245% | +0.21 | [-0.09, +0.52] | -10.63% | 12.73% |
| 32 | HMDB51 | 74.247% | 72.982% | +1.27 | [+0.93, +1.61] | -8.18% | 11.52% |
| 32 | SSv2 | 61.582% | 57.760% | +3.82 | [+3.62, +4.03] | -3.96% | 5.35% |
| 64 | UCF101 | 94.450% | 94.245% | +0.21 | [-0.09, +0.52] | -10.63% | 12.47% |
| 64 | HMDB51 | 74.247% | 72.982% | +1.27 | [+0.93, +1.61] | -8.18% | 11.06% |
| 64 | SSv2 | 61.581% | 57.757% | +3.82 | [+3.62, +4.03] | -3.96% | 4.59% |

## Evidence

The six implementations are the original accelerated RLT (rapid_rlt), RLT with a fused transformer (fused_rlt), full memoryless SPLIT-V (lean), prior fixed compact policy (quota), adaptive original student (adaptive) and adaptive refitted student (flux). The primary RLT uses rapid_rlt at batch 1 and fused_rlt at 8, 32 and 64. Both RLT controls were always measured.

- [Study design](design.json), [dispatch](dispatch.json) and [training calibration](calibration.csv)
- [Token scaling](profile.json), [transformer microbenchmark](transform.json), [end-to-end training pilot](pilot.json), [ablation trials](factor.json) and [factor effects](factors.csv)
- [Target comparisons](matched.csv), [all repeats](repeats.csv), [preflight checks](preflight.csv), [output comparisons](paired_outputs.csv), [cross-batch drift](regrouping.csv) and [job resources](jobs.csv)

### Batch 1

- [accuracy](b1/accuracy.csv), [paired](b1/paired.csv), [all targets](b1/all_targets.csv), [camera](b1/camera.csv), [regrouping](b1/regrouping.csv)
- [comparison](b1/comparison.csv), [trials](b1/trials.csv), [timed accuracy](b1/timed_accuracy.csv), [batch drift](b1/batch_drift.csv)
- [load](b1/load.csv), [trial load](b1/trial_load.csv), [supplemental](b1/supplemental.csv), [sensitivity](b1/sensitivity.csv)

### Batch 8

- [accuracy](b8/accuracy.csv), [paired](b8/paired.csv), [all targets](b8/all_targets.csv), [camera](b8/camera.csv), [regrouping](b8/regrouping.csv)
- [comparison](b8/comparison.csv), [trials](b8/trials.csv), [timed accuracy](b8/timed_accuracy.csv), [batch drift](b8/batch_drift.csv)
- [load](b8/load.csv), [trial load](b8/trial_load.csv), [supplemental](b8/supplemental.csv), [sensitivity](b8/sensitivity.csv)

### Batch 32

- [accuracy](b32/accuracy.csv), [paired](b32/paired.csv), [all targets](b32/all_targets.csv), [camera](b32/camera.csv), [regrouping](b32/regrouping.csv)
- [comparison](b32/comparison.csv), [trials](b32/trials.csv), [timed accuracy](b32/timed_accuracy.csv), [batch drift](b32/batch_drift.csv)
- [load](b32/load.csv), [trial load](b32/trial_load.csv), [supplemental](b32/supplemental.csv), [sensitivity](b32/sensitivity.csv)

### Batch 64

- [accuracy](b64/accuracy.csv), [paired](b64/paired.csv), [all targets](b64/all_targets.csv), [camera](b64/camera.csv), [regrouping](b64/regrouping.csv)
- [comparison](b64/comparison.csv), [trials](b64/trials.csv), [timed accuracy](b64/timed_accuracy.csv), [batch drift](b64/batch_drift.csv)
- [load](b64/load.csv), [trial load](b64/trial_load.csv), [supplemental](b64/supplemental.csv), [sensitivity](b64/sensitivity.csv)

## Reproduction scope

The original run tree, local data, model checkpoints and frozen calibration files are required for inference. The source snapshot starts from the previous batch-64 study at a5d728a. The execution records contain the source digests. Training pilots and the dispatch decision preceded all new evaluations.

Run checks.flux_series only after the locked fits and decoded manifests are present. The saved-file checks use checks.flux_verify and checks.flux_tables. They verify the full grid before exporting the combined tables. GPU timing comes from a shared desktop and excludes video decoding. Individual windows can lack valid load readings, so primary and supplemental measurements are listed separately.
