# SPLIT-V on the RTX 5070 | Five policy optimizations

## Faster in 47 of 54 settings

**The fixed-count compact policy came closest.** It beat accelerated RLT on model time in 47 of 54 settings, including all 18 at batch 1. It was faster on every paired repeat in 40 settings. It saved 11.21% on average. Seventeen settings passed the repeat and accuracy checks against RLT alone. Only two also met the accuracy requirement against both accelerated RLT and the previous full SPLIT-V policy.

### Results across three datasets

Top-1 accuracy is averaged equally over each dataset's target grid, seeds and official splits used here. The last column counts settings with lower average model time than accelerated RLT. Each setting combines one dataset, one target and one batch size. Previous full SPLIT-V refers to the memoryless policy. Page 2 compares the original recurrent policy separately.

| Implementation | UCF101 | HMDB51 | SSv2 | Faster out of 54 |
|---|---:|---:|---:|---:|
| Previous optimized RLT | 94.230% | 72.981% | 57.766% | 0 |
| Accelerated RLT | 94.241% | 72.995% | 57.768% | Reference |
| Previous full SPLIT-V | 94.636% | 74.735% | 61.875% | 0 |
| Full, variable | 94.633% | 74.761% | 61.885% | 2 |
| Compact, variable | 94.572% | 74.590% | 61.656% | 18 |
| Compact, fixed | 94.629% | 74.506% | 61.949% | 47 |
| Full, fixed | 94.581% | 74.771% | 61.963% | 33 |

Every new SPLIT-V implementation was faster on average than the previous optimized RLT in all 54 settings. Giving RLT the same shared projection, packing and weight optimizations reduced its own model time by 31.86% on average. The table uses this stronger comparison.

### Where the accuracy requirement failed

The primary experiment was the **variable-count compact policy**. Selective parent computation helped, but mean top-1 fell by 0.145 points on HMDB51 and 0.220 on SSv2 relative to previous SPLIT-V. It passed the joint test in zero settings. The fixed-count variant was a separate, prespecified experiment.

Mean gains over accelerated RLT were +0.388 points [0.079, 0.712] on UCF101, +1.511 [1.167, 1.844] on HMDB51 and +4.181 [3.969, 4.381] on SSv2 for the compact fixed policy. Its HMDB51 score fell 0.229 points below prior SPLIT-V, with a paired 95% interval of [-0.423, -0.050]. The timing subset also showed a loss on SSv2 at 25% against previous SPLIT-V. See page 5.

**Recommendation.** Keep the previous full policy where exact decisions matter. For low-latency single-clip inference, prioritize the fixed policies for a fresh evaluation. The most convincing result came from the lowest SSv2 target. Pages 6 and 7 show every measured combination.

## When both requirements held

### SSv2 validation at the 25% target

The fixed compact policy reached **59.791% top-1**, compared with 49.089% for accelerated RLT and 59.554% for previous SPLIT-V. The paired improvements were +10.702 percentage points [10.247, 11.150] and +0.237 [0.021, 0.448], respectively. This accuracy estimate covers 24,777 validation videos and three seeds.

The full policy with fixed counts reached 59.756%. Its improvement over previous SPLIT-V was +0.202 points [0.011, 0.392]. This variant also passed both checks at batch 1. The figures below are milliseconds per clip. Positive time savings favor SPLIT-V.

| Batch | RLT | Compact | Saved | Full | Saved |
|---|---:|---:|---:|---:|---:|
| 1 | 3.7464 | 1.9853 | +47.01% | 1.9023 | +49.22% |
| 8 | 0.6556 | 0.6423 | +2.04% | 0.7249 | -10.57% |
| 32 | 0.5820 | 0.6450 | -10.83% | 0.7207 | -23.83% |

The compact model saved 1.242 to 2.407 ms per clip over the nine paired batch-1 comparisons. At batch 8 the savings ranged from 0.75 to 40.48 microseconds. The batch-8 result is much more vulnerable to background activity. Both batch sizes use the same full-set accuracy estimate.

### A fixed target can yield different actual counts

At this target, both fixed policies used exactly **392 tokens per clip**. Accelerated RLT averaged 370.5 across the full set and 370.0 on the timed clips. The fixed policies used 5.82% more tokens on the full set. This comparison shows what happened under the training-calibrated target. It cannot establish the size of the gain at identical realized counts.

As a separate exploratory check, we restricted the compact fixed comparison to settings within 1% of RLT's average token use on both full and timed clips. Nine settings remained. Eight were faster and none passed both accuracy checks and the repeat requirement.

### What is consistent across budgets?

On SSv2 the compact fixed model's smallest accuracy advantage over accelerated RLT was 0.451 points. The one-sided 95% simultaneous lower bound across all four SSv2 targets was +0.063 points. On UCF101 its lowest difference was -0.185 at the 62.91% target. On HMDB51 it was -0.123 near 82.6%. These are target-specific estimates, with uncertainty shown on page 6.

### How this compares with the December 29 report

On the same 448 UCF101 clips at batch 8 and the 0.4 threshold, the earlier recurrent policy took 3.238 ms per clip and RLT took 2.255. Using the same separately timed stages, compact fixed SPLIT-V now takes 0.992 ms and accelerated RLT takes 1.048. The selector fell from 1.114 to 0.051 ms. This comparison spans sessions, policy changes and different realized token counts.

Relative to the earlier report's Table 1, compact fixed top-1 changed by -0.045 points on UCF101, +0.017 on HMDB51 and -0.135 on SSv2. Only the SSv2 interval excluded zero [-0.248, -0.026]. The historical comparison includes differences in batch size and UCF101 checkpoints.

## What changed on the GPU

### 1. Compute parent features only where needed

A region can reuse earlier content, add one coarse parent or add four fine children. The compact selector now sees pooled child features, their spatial variation and motion before any parent projection. Across the 54 timing settings the fixed compact policy projected about 86 of 392 possible parents per clip, skipping 78%. The full policy still projects every parent.

### 2. Fuse selection and motion operations

CUDA kernels pool the child features, calculate variation, convert scores to masks and rank regions. The selector runs through a captured CUDA Graph. At batch 8, mean selection time fell from 0.124 ms for accelerated full variable SPLIT-V to 0.052 ms for compact fixed SPLIT-V. Accelerated RLT still needed only 0.027 ms.

### 3. Reduce packing and memory traffic

The accelerated paths use BF16 matrix projections and cached linear weights. The packer gathers four floats per vector and applies child position offsets on demand for RLT and the compact paths. Delayed parent projection counts toward assembly. The table shows the UCF101 36.98% target at batch 8, in milliseconds per clip.

| Method | Embed | Select | Assemble | Transformer | Model |
|---|---:|---:|---:|---:|---:|
| Previous SPLIT-V | 1.035 | 0.133 | 0.032 | 0.916 | 2.082 |
| Accelerated RLT | 0.070 | 0.027 | 0.027 | 0.923 | 1.025 |
| Full, variable | 0.102 | 0.123 | 0.029 | 0.851 | 1.076 |
| Compact, variable | 0.069 | 0.050 | 0.078 | 0.849 | 1.007 |
| Compact, fixed | 0.069 | 0.051 | 0.057 | 0.816 | 0.928 |

### 4. Retain accuracy through teacher supervision

The compact model trained for 24 epochs to match the full policy's probabilities, action choices, score differences and expected token cost. Distillation retained much of the accuracy gain over RLT. The HMDB51 deficit remains a concrete weakness.

### 5. Schedule by batch size

A fixed count permits classifier graph replay at batches 1 and 8. Batch 32 uses the same eager packed transformer as variable-count methods. The compact fixed model won 18, 17 and 12 of 18 settings at batches 1, 8 and 32. Mean time savings were 25.41%, 6.96% and 1.26%. These gains combine scheduling and selection. On a single UCF101 training clip the fixed policy took 2.233 ms with graph replay and 3.424 ms without it. This pilot isolates replay on one input only.

## How the comparison was run

### Hardware and study boundaries

One GeForce RTX 5070, 12,227 MiB VRAM, driver 610.88, Windows 11 Home with WDDM, Core i9-14900F and 32 GiB RAM. The local environment used Python 3.12.15 and PyTorch 2.14.1+cu132 with CUDA 13.2, BF16 backbone autocast and FP32 policy scoring. The model uses segmented attention with separate sequences for each clip.

The 15 student fits took 0.19 hours, full evaluation 1.63 hours and primary timing 4.96 hours, excluding separate verification and supplemental jobs. The highest observed device-wide memory was 11,024 MiB during training. Peak temperature was 74 degrees C.

### Training, calibration and evaluation

We reused frozen backbones and full memoryless teachers for seeds 0, 1 and 2. Each fit used 4,096 training clips for UCF101 and SSv2 or 2,816 for HMDB51. An additional 512 training clips set prices and fixed region counts, and 128 served as separate student checks. Evaluation IDs were excluded from fitting and calibration within each split. These evaluation sets had been seen in earlier campaigns.

| Dataset | Split | Clips per split | Targets | Primary records |
|---|---:|---:|---:|---:|
| UCF101 | Test 1 | 3,783 | 7 | 1,323 |
| HMDB51 | Test 1, 2, 3 | 1,530 | 7 | 3,969 |
| SSv2 | Validation | 24,777 | 4 | 756 |

Each clip used 16 frames at 224 by 224. UCF101 and HMDB51 used centered sampling with stride four. SSv2 used 16 segment centers. Full evaluations used batch 32 and the last partial batch. Sample IDs and labels returned by the workers matched the frozen order.

### Timing and decision rule

Each of **6,048 repeat files** holds a directly timed forward pass and a separate breakdown on 448 identical IDs per split, after two warmup batches per pass. The three repeats randomized batch size, target and method order. CUDA synchronization enclosed each interval. Whole-model time includes embedding through top-1 prediction. It excludes decoding, host transfer, normalization and graph setup. Additional synchronization means the diagnostic stages need not sum to the direct time.

For each setting we averaged within-seed medians equally across seeds and splits. Savings are relative to RLT's corresponding mean. A joint win requires every paired repeat to be faster and the lower 95% paired accuracy bound to reach zero or better against both accelerated RLT and previous full SPLIT-V.


## What the audit found

### Implementation checks and full evaluation

The training-only preflight passed 14,295 clip, method and target checks across all three datasets at seed 0. It verified masks, packing and logits against each new method's own reference on real, partial and synthetic batches. Across all 15 evaluations the unchanged RLT and SPLIT-V controls reproduced their archived class predictions and token counts exactly.

Each full comparison covered 473,157 clip, seed and target combinations. Accelerated RLT preserved all 185,477,544 regional decisions, yet changed 1,059 predicted classes. Accelerated full variable SPLIT-V changed 95,745 regions and 1,372 predictions, including 745 with unchanged masks. Changing BF16 projection and execution can affect close decisions. These paths do not guarantee identical predictions.

### Accuracy uncertainty and batch boundaries

The paired 95% intervals use 2,000 bootstrap resamples of 707 UCF101 source groups, 4,243 distinct HMDB51 videos across splits or 24,777 SSv2 videos. Each resample kept the three fitted seeds together. Intervals are pointwise. The separate one-sided bound uses the maximum centered error across targets for one dataset and method pair. It does not account for searching across candidates or datasets.

Across 301,056 decisions per batch size, regrouping the timed clips changed 768, 422 and 9 class predictions at batches 1, 8 and 32 relative to full evaluation. The corresponding numbers of changed masks were 28,324, 14,861 and 47. The separate timing cohort cannot establish full-set accuracy at every batch size.

**Important exception.** On the 448 timed SSv2 clips at 25%, compact fixed SPLIT-V beat accelerated RLT by 7.96 and 8.04 points at batches 1 and 8. It trailed previous SPLIT-V by 1.79 points [-3.27, -0.30] and 1.64 [-3.13, -0.15]. This loss also appeared at batch 32 on those IDs. The two full-set wins warrant independent verification.

### Shared Windows desktop

Across 17,237 load samples, the highest per-job 95th percentile of other 3D activity was 2.86%, with a peak of 16.99%. Windows reported 5,969 invalid counter entries, which can understate activity. Process snapshots covered 1,725 trial windows. They showed desktop activity and no captured Fusion 360 rendering. Short overlaps could be missed.

Sixteen windows lacked samples and three had median other 3D activity above 5%. All seven methods ran again in each of the 16 affected blocks. Substituting these 112 measurements changed no speed ranking against RLT or joint decision. One extra window still lacked a sample. All primary figures retain the original trials.

## Evidence index

- [Seven-page report and full budget charts](SPLIT_V_Policy_Optimization_5070.pdf)
- [Study design](design.json) and run manifests, locked inputs, student weights, predictions and trial JSONs in the local `runs/rtx5070/rapid/` archive
- [Main comparison by target and batch size](comparison.csv) and [repeat distributions](timing.csv)
- [Full evaluation sets](accuracy.csv), [paired estimates](paired.csv) and [simultaneous lower bounds by dataset](all_targets.csv)
- [Saved mask audit](verified_masks.csv), [accuracy on timing cohorts](timed_accuracy.csv) and [batch regrouping differences](batch_drift.csv)
- [Direct and staged repeats](trials.csv), [trial load readings](trial_load.csv) and [load coverage](load.csv)
- [Additional trials](supplemental.csv) and [sensitivity to substituting those trials](sensitivity.csv)

The bundled files include code, policy weights, saved outputs and underlying timing records. Repeating inference requires the original datasets, backbones and local project setup. The full evaluation files contain ordered IDs, labels, predicted classes, margins, lengths and packed selection masks.

The table keys are `fine_rlt` for previous optimized RLT, `rapid_rlt` for accelerated RLT, `lean` for previous full memoryless SPLIT-V, `rapid_full` for full variable, `sparse` for compact variable, `quota` for compact fixed and `quota_full` for full fixed.

## Comparison with the December 29 report

- [Paired historical accuracy](historical_accuracy.csv) and [same-ID UCF101 timing comparison](historical_timing.csv)

Table 1 in the 29-page report used the original recurrent policy. The compact fixed policy changed top-1 by -0.045 points [-0.539, 0.452] on UCF101, +0.017 [-0.233, 0.249] on HMDB51 and -0.135 [-0.248, -0.026] on SSv2. These paired historical differences describe the complete systems, including different evaluation batch sizes and UCF101 checkpoints. They do not isolate policy training.

The original table used 496 clips at batch 8. Restricting both studies to the same ordered 448 IDs and separately synchronized stages at the 0.4 threshold, recurrent SPLIT-V took 3.238 ms per clip and RLT 2.255. Compact fixed SPLIT-V now takes 0.992 ms and accelerated RLT 1.048. The 69.4% SPLIT-V reduction combines model, count, execution and measurement changes across sessions. The direct current comparison is 0.928 vs 1.0245 ms. The older study used a single policy seed for this timing point. The new study averages three seed medians.
