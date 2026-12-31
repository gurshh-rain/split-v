# SPLIT-V on the RTX 5070 | Batch 64

## Faster at 13 of 18 targets

**Compact fixed SPLIT-V saved 1.00% of model time on average across targets.** It was faster than accelerated RLT on every repeat at six targets. Only one of those also had a positive lower accuracy bound against RLT. None cleared the additional accuracy requirement against prior SPLIT-V.

### Model time and full-set accuracy

| Policy | UCF101 | HMDB51 | SSv2 | ms/clip | Faster / 18 |
|---|---:|---:|---:|---:|---:|
| Previous RLT | 94.230% | 72.981% | 57.764% | 2.322 | 0 |
| Accelerated RLT | 94.241% | 72.995% | 57.764% | 1.654 | Ref. |
| Prior SPLIT-V | 94.636% | 74.734% | 61.877% | 2.631 | 0 |
| Full variable | 94.633% | 74.761% | 61.887% | 1.742 | 0 |
| Compact variable | 94.572% | 74.588% | 61.654% | 1.648 | 10 |
| Full fixed | 94.581% | 74.771% | 61.964% | 1.727 | 1 |
| Compact fixed | 94.626% | 74.498% | 61.944% | 1.630 | 13 |

Each dataset score averages top-1 over its targets, three seeds and the official splits used here. Time is the average across 18 targets. The last column counts targets with lower mean model time than accelerated RLT. Prior SPLIT-V is the full memoryless policy.

### Compact fixed versus accelerated RLT

| Dataset | SPLIT-V ms | RLT ms | Saved | Faster | Every run |
|---|---:|---:|---:|---:|---:|
| UCF101 | 1.542 | 1.609 | +3.94% | 7/7 | 6/7 |
| HMDB51 | 1.762 | 1.804 | +2.29% | 6/7 | 0/7 |
| SSv2 | 1.552 | 1.472 | -6.42% | 0/4 | 0/4 |

Times are per clip. Savings average the percentage reduction at each target, so they can differ from the percentage change between the displayed mean times. “Every run” requires a win in all nine paired comparisons per target, or all 27 on HMDB51.

**The primary candidate was compact variable.** It won ten targets on average and three on every repeat. Its mean per-target time increased by 0.26%. Compact fixed was a prespecified secondary candidate. No single implementation beat accelerated RLT on every budget without sacrificing accuracy.

### Decision at batch 64

The largest unresolved gap is SSv2. Compact fixed SPLIT-V improved accuracy by 4.18 percentage points there while losing on time at all four targets. A matched replay experiment must save about 5.1 ms per batch on average to close that gap alone. Compare the same masks, model outputs and peak memory with classifier replay enabled and disabled before changing the policy.

## Accuracy across the three datasets

### Compact fixed versus accelerated RLT

| Cohort | SPLIT-V | RLT | Gap, pp | Paired 95% CI |
|---|---:|---:|---:|---:|
| UCF101 | 94.626% | 94.241% | +0.385 | [+0.07, +0.71] |
| HMDB51 | 74.498% | 72.995% | +1.503 | [+1.16, +1.84] |
| SSv2 | 61.944% | 57.764% | +4.180 | [+3.97, +4.38] |

SPLIT-V scored higher at 12 of 18 targets. Nine paired intervals had a positive lower limit. Only the 28.48% UCF101 target also won every timing repeat, saving 4.80% of model time and gaining 1.066 points [0.40, 1.76]. It used 447 tokens per clip versus 467.5 on average for RLT.

### Compact fixed versus prior memoryless SPLIT-V

| Cohort | Compact | Prior | Gap, pp | Paired 95% CI |
|---|---:|---:|---:|---:|
| UCF101 | 94.626% | 94.636% | -0.010 | [-0.15, +0.13] |
| HMDB51 | 74.498% | 74.734% | -0.236 | [-0.43, -0.05] |
| SSv2 | 61.944% | 61.877% | +0.067 | [-0.02, +0.15] |

The HMDB51 difference is a measurable loss against the prior policy. Only SSv2 cleared the simultaneous accuracy test against RLT across all its targets, with a one-sided lower bound of +0.074 points. No dataset cleared that test against prior SPLIT-V.

### Higher camera motion

| Group | SPLIT-V | RLT | Gap, pp | Paired 95% CI |
|---|---:|---:|---:|---:|
| UCF101 | 93.675% | 94.137% | -0.461 | [-0.95, +0.03] |
| HMDB51 | 75.308% | 74.557% | +0.752 | [+0.38, +1.13] |
| SSv2 | 64.423% | 62.697% | +1.727 | [+1.43, +2.02] |

HMDB51 uses its moving-camera annotation. UCF101 and SSv2 use the high end of a displacement measure with cutoffs set on training data. The small UCF101 deficit remains uncertain. These exploratory comparisons average all target indices, with repeated HMDB51 clips grouped.

**Sampling matters.** At the 25% SSv2 target, the 448 timed clips showed a loss of 1.79 points [−3.27, −0.37] against prior SPLIT-V. Full validation used all 24,777 clips and remains the primary accuracy measure.

### Realized token counts

The target indices were fixed in advance. Compact fixed used 3.60% fewer tokens on UCF101 and 0.62% fewer on HMDB51 than accelerated RLT, averaged over the full evaluations. It used 5.66% more on SSv2. These comparisons do not measure equal realized compute. The table on page 5 shows actual counts.

## Why the speed advantage narrows

The largest change is in the transformer. On average, compact fixed SPLIT-V saved 1,257 microseconds per clip there at batch 1 and 44 at batch 64. At batch 64 its selector and packing together cost 23 microseconds more per clip than RLT.

| Batch | Faster | Every run | Time saved | Select µs | Joint pass |
|---|---:|---:|---:|---:|---:|
| 1 | 18/18 | 16/18 | +25.41% | 263.5 | 1/18 |
| 8 | 17/18 | 17/18 | +6.96% | 52.3 | 1/18 |
| 32 | 12/18 | 7/18 | +1.26% | 29.2 | 0/18 |
| 64 | 13/18 | 6/18 | +1.00% | 27.9 | 0/18 |

At batches 1 and 8 the fixed policy replays a CUDA Graph for the classifier. At 32 and 64 both accelerated methods use the eager packed classifier. Larger batches also amortize launch overhead. These are combined implementation and workload effects. The data do not isolate a causal share for each.

### Batch 64 cost difference in microseconds per clip

| Stage | UCF101 | HMDB51 | SSv2 | RLT mean |
|---|---:|---:|---:|---:|
| Embedding | 0.0 | 0.0 | +0.2 | 59.7 |
| Selection | +11.5 | +11.5 | +11.2 | 16.5 |
| Packing | +8.0 | +12.1 | +19.1 | 6.9 |
| Transformer | -82.2 | -59.7 | +51.0 | 1575.8 |
| Model | -66.8 | -42.6 | +80.2 | 1654.3 |

Positive differences cost SPLIT-V more. RLT mean is the reference time across all targets. Stage timing synchronizes each operation, while the model timer synchronizes only the outer boundaries. Medians and separate passes mean the rows need not add exactly.

### SSv2 timing subset

| Target | V tokens | RLT tokens | V ms/clip | RLT ms/clip | Saved |
|---|---:|---:|---:|---:|---:|
| 25% | 392 | 370.0 | 0.678 | 0.615 | -10.27% |
| 40% | 627 | 591.0 | 1.116 | 1.054 | -5.90% |
| 60% | 941 | 887.3 | 1.809 | 1.716 | -5.41% |
| 80% | 1254 | 1204.0 | 2.604 | 2.502 | -4.10% |

Compact fixed used 803.5 tokens per clip versus 763.1 for RLT, a 5.3% difference. Its transformer cost an extra 51 µs per clip. Next, calibrate matched mean counts on training clips, then measure the locked policies on held-out clips. Keep this evaluation separate from tuning.

## What the audit checked

### Matched inputs and timing

UCF101 split 1 has 3,783 test clips. Each HMDB51 split has 1,530 test clips, with 4,243 distinct videos across three splits. SSv2 has 24,777 validation clips. All three seeds used the prior checkpoints and training-calibrated targets. These previously evaluated splits were reused for measurement only.

The loader verifies each worker’s filename and label. All 2,016 primary trials had distinct JSON files and matched the same 448 measured IDs per split as batches 1, 8 and 32. Each direct and diagnostic pass used two separate warmup batches before seven measured batches of 64. Inputs were 16 frames at 224 × 224, with BF16 backbone autocast and FP32 scoring.

The model timer spans embedding through top-1. It excludes decoding, transfer, normalization and graph setup. Methods and targets were randomized within repeats. Pass order alternated. Results average three-repeat medians equally over seeds and splits. Repeats are technical measurements on one desktop.

### Output checks and uncertainty

The initial capacity check exposed a 32-clip packer limit. The corrected CUDA gather sums offsets across both halves of the batch. Training-only, synthetic and short-batch probes passed 53,625 reference comparisons of masks, packing and logits across the five accelerated paths. Full evaluations separately retained masks, labels, counts, margins and predictions.

Regrouping 3,312,099 full method–target–clip predictions from batch 32 to 64 changed 142 masks and 2,365 predictions. The two RLT paths agreed on all 473,157 selection masks but differed on 1,006 predictions. Identical selection alone does not establish numerical equivalence. Direct and staged timing passed the repeat checks.

Intervals use 2,000 paired bootstrap draws over UCF101 source groups, recurring HMDB51 videos and SSv2 clips. They condition on fixed seeds. The simultaneous bound covers one baseline and target grid at a time. It does not adjust for choosing among policies or datasets.

### Shared Windows desktop

Across 5,299 samples, the highest job-level 95th percentile of other 3D activity was 4.25%, peaking at 5.87%. Windows reported 381 invalid counters. Process snapshots covered 529 of 2,016 trials and showed desktop activity with no captured Fusion rendering. Short overlaps may be missed. Seven trials exceeded the 5% median threshold. All seven methods were repeated in five blocks, preserving every primary reading.

Substituting the 35 additional trials changed no speed ranking against accelerated RLT and no joint decision. One extra HMDB51 window still measured 5.19% other 3D activity. All primary windows had readings. Median CPU use stayed below 40%. Invalid counters can understate interference. These timings describe a shared desktop.

The 448-clip subset differed from the full batch-64 passes on four masks and five predictions out of 301,056 matched observations. The supplied comparison table includes ranges and quartiles. The trial table records every repeat.

## Evidence index

- [Full accuracy](accuracy.csv), [paired estimates](paired.csv), [simultaneous bounds](all_targets.csv) and [camera subgroups](camera.csv)
- [Model time and distributions](comparison.csv), [all trial timings](trials.csv) and [timed-subset accuracy](timed_accuracy.csv)
- [Reference probes](preflight.csv), [full comparisons](verified_masks.csv), [batch-32 regrouping](regrouping.csv) and [timed cohort drift](batch_drift.csv)
- [Per-job load](load.csv), [trial load](trial_load.csv), [additional measurements](supplemental.csv) and [sensitivity results](sensitivity.csv)
- [Previous study design](../rapid_study/design.json), [original batch comparison](../rapid_study/comparison.csv) and [extension hashes](extension.json)

The compact fixed policy is `quota`, compact variable is `sparse`, full fixed is `quota_full`, and full variable is `rapid_full`. Controls are `rapid_rlt` for accelerated RLT, `fine_rlt` for previous RLT and `lean` for prior memoryless SPLIT-V. The recurrent version was not re-timed at batch 64.

Timing records describe inference on one RTX 5070. The statistics include pointwise paired intervals, per-target timing ranges, quartiles, median savings and all individual trials. The timing subset comparison with the full evaluation changed 4 masks and 5 predictions in 301,056 observations. Compared directly with the earlier batch-32 timing subset, no masks changed and 56 predictions changed.

The frozen study uses `python -m checks.batch64_series`, then `python -m checks.batch64_matched` after all 15 evaluations have passed. The saved-file audit is `python -m checks.batch64_audit`. The one-round load sensitivity analysis is `python -m checks.batch64_repeat`. These commands require the original local run tree and its data and checkpoints.
