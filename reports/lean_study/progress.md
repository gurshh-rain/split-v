# RTX 5070 · SPLIT-V results by seed

30 December 2026 · [Full report and audit](report.md)

**15/15 held-out evaluations saved · 6,048/6,048 timing records saved**

All eight stages are complete. The separate replay reproduced all 747 historical prediction differences. Repeating 35 measurements under lower desktop load preserved all aggregate win directions against fine-only RLT.

| Dataset | Teachers used | Student fits | Evaluations | Timing records |
|---|---:|---:|---:|---:|
| UCF101 split 1 | 3/3 | 3/3 | 3/3 | 1323/1323 |
| HMDB51 split 1 | 3/3 | 3/3 | 3/3 | 1323/1323 |
| HMDB51 split 2 | 3/3 | 3/3 | 3/3 | 1323/1323 |
| HMDB51 split 3 | 3/3 | 3/3 | 3/3 | 1323/1323 |
| Something-Something V2 validation | 3/3 | 3/3 | 3/3 | 756/756 |

Each verified timing record covers two passes on 448 matched clips, one timed at the outer model boundaries and one timed at each stage.

The UCF101 memoryless teachers were already available. Each new teacher is counted here after its student fit has locked the checkpoint. All runs share one GPU and execute sequentially.

## Full-set accuracy

Equal-weight mean across each dataset’s target grid. Intervals use 2,000 paired bootstrap draws. Three-seed averages appear as mean.

| Dataset | Seed | Hardware-aware | Fine-only RLT | Gap in points | 95% interval |
|---|---:|---:|---:|---:|---:|
| UCF101 split 1 | 0 | 94.657% | 94.230% | +0.427 | +0.072 to +0.812 |
| UCF101 split 1 | 1 | 94.664% | 94.230% | +0.434 | +0.148 to +0.727 |
| UCF101 split 1 | 2 | 94.487% | 94.230% | +0.257 | -0.050 to +0.565 |
| UCF101 split 1 | mean | 94.602% | 94.230% | +0.373 | +0.108 to +0.659 |
| HMDB51 split 1 | 0 | 75.845% | 74.715% | +1.130 | +0.261 to +1.914 |
| HMDB51 split 1 | 1 | 76.620% | 74.790% | +1.830 | +1.036 to +2.614 |
| HMDB51 split 1 | 2 | 75.098% | 74.155% | +0.943 | +0.187 to +1.671 |
| HMDB51 split 1 | mean | 75.854% | 74.553% | +1.301 | +0.750 to +1.843 |
| HMDB51 split 2 | 0 | 74.743% | 73.259% | +1.485 | +0.728 to +2.222 |
| HMDB51 split 2 | 1 | 73.212% | 71.998% | +1.214 | +0.495 to +2.026 |
| HMDB51 split 2 | 2 | 74.874% | 73.595% | +1.279 | +0.588 to +1.980 |
| HMDB51 split 2 | mean | 74.276% | 72.951% | +1.326 | +0.809 to +1.867 |
| HMDB51 split 3 | 0 | 72.810% | 70.906% | +1.905 | +1.195 to +2.652 |
| HMDB51 split 3 | 1 | 74.006% | 71.905% | +2.101 | +1.373 to +2.792 |
| HMDB51 split 3 | 2 | 73.894% | 71.503% | +2.390 | +1.690 to +3.091 |
| HMDB51 split 3 | mean | 73.570% | 71.438% | +2.132 | +1.593 to +2.652 |
| Something-Something V2 validation | 0 | 61.437% | 57.802% | +3.635 | +3.408 to +3.862 |
| Something-Something V2 validation | 1 | 61.814% | 57.645% | +4.169 | +3.898 to +4.420 |
| Something-Something V2 validation | 2 | 61.557% | 57.852% | +3.705 | +3.465 to +3.943 |
| Something-Something V2 validation | mean | 61.603% | 57.766% | +3.837 | +3.653 to +4.032 |
| HMDB51 all splits | 0 | 74.466% | 72.960% | +1.506 | +1.062 to +1.959 |
| HMDB51 all splits | 1 | 74.613% | 72.898% | +1.715 | +1.263 to +2.149 |
| HMDB51 all splits | 2 | 74.622% | 73.084% | +1.538 | +1.135 to +1.957 |
| HMDB51 all splits | mean | 74.567% | 72.981% | +1.586 | +1.277 to +1.899 |

## Measurement limits

SSv2 uses its official validation labels. Each HMDB51 split uses its own train and test sets. The training targets were frozen before scoring. Realized token counts can differ. The compact policy takes a motion-only path at training targets of at least 73%. Exact implementation checks compare the two RLT paths and the two full parallel policies separately.

Shared desktop timing includes overlapping simulation activity during the first HMDB51 block. Treat these timings as load-dependent. Small differences may be noise.

[Per-budget accuracy](accuracy.csv) · [Paired intervals](paired.csv) · [Frozen design](design.json) · Raw records in the local `runs/rtx5070/lean/` archive

[Validated timings](timing.csv) · [All trials](trials.csv) · [Sampled load](load.csv)
