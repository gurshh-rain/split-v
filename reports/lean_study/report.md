# SPLIT-V on the RTX 5070

## The accuracy-preserving choice

Keep the optimized memoryless policy, **Lean**, when every decision must stay the same. Across all 54 dataset, budget and batch combinations, its mean model time was lower than the previous parallel implementation. The reduction averaged **3.46%** and ranged from 1.35% to 7.73%. Every paired repeat favored Lean in 42 combinations. No matched full-set action, token count or top-1 prediction changed.

### How much accuracy does the smaller model retain?

The hardware-aware student learned to imitate SPLIT-V while paying a penalty for estimated transformer time. The table averages top-1 accuracy over each dataset's fixed target grid. The last column counts combinations where the student had lower mean latency than fine-only RLT.

| Dataset | Fine-only RLT | Lean | Aware student | Faster |
|---|---:|---:|---:|---:|
| UCF101 | 94.230% | 94.636% | 94.602% | 6 / 21 |
| HMDB51 | 72.981% | 74.735% | 74.567% | 3 / 21 |
| SSv2 | 57.766% | 61.875% | 61.603% | 2 / 12 |

The student's average advantage over fine-only RLT was **+0.373, +1.586 and +3.837 percentage points**, respectively. The paired 95% intervals were [+0.108, +0.659], [+1.277, +1.899] and [+3.653, +4.032]. Against Lean, the differences were -0.034 [-0.139, +0.069], -0.168 [-0.320, -0.025] and -0.272 [-0.362, -0.185] points. HMDB51 and SSv2 show a measurable cost to compressing the policy.

### Only one budget passed at two batch sizes

The student beat the original RLT implementation on time in 54 of 54 combinations. Fine-only RLT removes unused work while preserving RLT's decisions. It reduced the student's wins to **11 of 54**. Seven also had a nonnegative accuracy estimate. Only two passed the stricter test of faster timing on every paired repeat and a nonnegative lower 95% accuracy bound.

Both were on Something-Something V2 (SSv2) at 80%. Full validation accuracy was 63.112% versus 62.958%, a paired gain of 0.155 points [0.007, 0.297]. The models used 1,204.06 and 1,203.99 tokens per clip. Times below are milliseconds per clip. Positive savings favor the student.

| Batch | Aware student | Fine-only RLT | Time saved | Faster repeats |
|---|---:|---:|---:|---:|
| 1 | 5.6193 | 5.5048 | -2.08% | 4 / 9 |
| 8 | 3.0390 | 3.0470 | +0.26% | 9 / 9 |
| 32 | 3.1019 | 3.1081 | +0.20% | 9 / 9 |

These two results share one accuracy estimate. A saving of 6 to 8 microseconds per clip on a shared desktop is too small to justify replacing RLT across budgets.

## Where the time goes

At lower budgets the student still generates coarse parent embeddings for every region. RLT only needs the fine tokens. **Removing the entire selector would still leave a gap** in the UCF101 example below, even if its full measured time translated into savings.

### UCF101 at a 36.98% target and batch 8

Milliseconds per clip. Each stage was timed in a separate diagnostic pass with additional synchronization. The directly measured model time is the number to compare.

| Implementation | Embed | Select | Pack | Transformer | Model |
|---|---:|---:|---:|---:|---:|
| Original RLT | 1.025 | 0.060 | 0.134 | 0.988 | 2.135 |
| Fine-only RLT | 0.732 | 0.031 | 0.031 | 0.991 | 1.762 |
| Prior parallel | 1.025 | 0.167 | 0.141 | 0.915 | 2.155 |
| Lean | 1.025 | 0.132 | 0.033 | 0.919 | 2.073 |
| Aware student | 1.025 | 0.057 | 0.031 | 0.921 | 1.996 |

The student spent 0.293 ms more on embeddings and saved about 0.069 ms on the transformer against fine-only RLT. Its total deficit was 0.234 ms. Across the 18 targets, selector-only time fell substantially as we simplified the policy.

| Selector, ms per clip | Batch 1 | Batch 8 | Batch 32 |
|---|---:|---:|---:|
| Prior parallel | 0.603 | 0.168 | 0.137 |
| Lean | 0.458 | 0.133 | 0.099 |
| Aware student | 0.240 | 0.052 | 0.029 |
| Fine-only RLT | 0.170 | 0.033 | 0.020 |

### What the ablations show

Lean beat original RLT in 39 combinations and fine-only RLT in zero. The always-spatial student scored 53 and zero. Budget-based routing improved those counts to 54 and 12. Adding the hardware penalty yielded 54 and 11, with 8.57% lower model time on average than prior parallel. Routing explains more of the speed advantage than the penalty. These are combined implementation gains.

SSv2 at 25% shows why spatial information is worth keeping. The student reached 59.25% versus RLT's 49.09% at 381.5 versus 370.5 tokens, but took 23.54% longer at batch 32. At UCF101's 62.91% target it lost 0.344 points [-0.636, -0.053]. Averages hide both effects.

**Next experiment.** Predict which regions need parents from the fine tokens and motion, then compute parents only there. Measure the extra indexing cost and the fraction of parents skipped on training clips before fitting a new policy. Retain Lean as the reference for accuracy.

## Eight stages and their controls

### 1 to 4  /  Inference and the RLT comparison

**1. Simplify the memoryless GRU.** Remove the matrix product against a known zero hidden state. Keep the gated bias and log-softmax to preserve rounding near ties. The reference was the previous CUDA Graph memoryless implementation. Recurrent SPLIT-V results are historical context only.

**2. Fuse motion calculations.** Keep FP32 accumulation order and write motion and cosine features into reusable graph buffers. Check both tensor layouts against the reference.

**3. Pack selected tokens on the GPU.** Use stable indexing, run lengths and a gather with one host length read. In the exploratory batch-8 ablation, packing fell from 0.158 to 0.044 ms per clip. The training-only ablation ran under elevated CPU load.

**4. Optimize RLT too.** Give RLT the same motion and packing optimizations and skip parent embeddings. Match the original RLT masks, lengths and predictions on identical batches.

### 5 to 7  /  Training compact policies

**5. Distill a spatial student.** Use 32 channels, a depthwise spatial filter, temporal differences and a gated head. Each fit used 14 passes over 2,048 training clips, then 256 other training clips for paired refinement with labels and teacher guidance. Another 512 training clips calibrated the prices. The 15 fits used three original UCF101 teachers and 12 newly trained memoryless teachers across HMDB51 and SSv2.

**6. Route by budget.** At a training-calibrated fraction of at least 73%, use a motion-only branch with 16 channels. Below that cutoff, retain the spatial branch. Routing is fixed by budget for every clip. The conditional control shares weights with the always-spatial student.

**7. Price transformer time.** Train a paired copy from the same initialization with a 0.15 weight on predicted milliseconds. Fit a quadratic to measured UCF101 training batches at 12 token counts from 196 to 1,568, using batch 8 with a batch-32 check. The proxy omits embedding and selection costs. It cannot capture all batch-size effects.

### 8  /  Freeze and evaluate

Use three seeds per split. UCF101 split 1 contains 3,783 test clips. HMDB51 has 1,530 test clips per official split, with all three splits included. SSv2 uses 24,777 official validation clips. Each input contains 16 frames at 224 by 224. UCF101 and HMDB51 use a centered stride of four. SSv2 uses segment centers.

The study reused evaluation splits from earlier experiments. Targets, checkpoints and prices were locked before scoring each fit. Worker-returned IDs and labels matched the manifests. Training and calibration IDs were disjoint from the corresponding final split.

## How the measurements were paired

### Hardware and execution

Windows 11 Home, RTX 5070 with 12,227 MiB VRAM, WDDM driver 610.88, Core i9-14900F and 32 GiB RAM. PyTorch 2.14.1+cu132 used CUDA 13.2 with BF16 backbone autocast and FP32 policy scoring. Device-wide peaks during the main jobs were 8,830 MiB and 73 degrees C.

The main jobs took 10.93 hours for teacher training, 0.21 for student fitting, 1.51 for full evaluation and 6.69 for timing. Those totals exclude setup and the separate audit jobs. The working branch was split-V-cuda at base a0ae97a9. Recorded source hashes identify the uncommitted implementation.

### Same clips, budgets and batch conditions

There were seven targets each on UCF101 and HMDB51, and four on SSv2. HMDB51 averages corresponding threshold positions across its splits. Actual token counts varied at fixed targets. Mean counts for the student versus RLT were 818.1 versus 833.2 on UCF101, 892.5 versus 890.8 on HMDB51 and 779.3 versus 760.4 on SSv2.

All seven methods saw the same 448 timed IDs per split at batch sizes 1, 8 and 32. We used two warmup batches per pass, three repeats per seed and randomized interleaving. Each of 6,048 JSON records contains one whole-model pass and one separately timed breakdown. CUDA synchronization brackets each measured interval. Whole-model time runs from embedding through argmax and excludes decoding, host transfer, normalization and graph setup.

Timing summaries average the three-repeat medians equally over seeds and splits. All paired repeats must favor a method to meet the timing test. The ranges below cover all nine paired measurements for the SSv2 80% target. Negative savings mean slower inference.

| Batch | Student range, ms | RLT range, ms | Savings, microseconds |
|---|---:|---:|---:|
| 1 | 5.186 to 6.010 | 5.243 to 6.108 | -383.90 to +281.95 |
| 8 | 3.031 to 3.046 | 3.035 to 3.056 | +1.34 to +16.14 |
| 32 | 3.097 to 3.105 | 3.106 to 3.111 | +3.11 to +9.33 |

### What the intervals cover

Full-set accuracy uses batch 32 with the final partial batch retained. We averaged targets, seeds and splits equally. The 2,000 paired bootstrap draws resampled 707 UCF101 source groups, 4,243 distinct HMDB51 videos shared across splits, or individual SSv2 videos. Pointwise intervals condition on the fitted seeds and do not adjust for multiple comparisons.

The 448-clip SSv2 timing subset alone gave +0.967 points [-0.074, +2.083] at batch 8 and +0.893 [-0.149, +2.009] at batch 32. Both include zero. The two qualifying comparisons rely on the full validation estimate and cannot establish accuracy for every batch shape.

## What the audit ruled out

### Exact implementations and edge cases

For each pair, Lean versus prior parallel and fine-only versus original RLT, the full passes checked **185,477,544 region decisions and 473,157 clip, seed and budget predictions**. All matched within each pair. Full-set files retain IDs, labels, predictions and lengths. Masks were compared live. Timing records retain first-repeat masks in 2,016 compressed files and digests for every repeat. Same-condition repeats agreed.

Separate checks covered 512 training clips, batches 1, 8 and 32, partial batches, constant frames, scene cuts, alternation, checkerboards and repeated calls. On 512 packed comparisons the token fields and classifier logits matched exactly. Full-set parity covers actions and top-1 outputs. We did not save or compare every full-set logit.

### Regrouping can change a decision

Against historical RLT, 747 predictions differed with unchanged lengths. Three were on HMDB51 and 744 on SSv2. All 747 reproduced with the original padded batch-16 and current packed batch-32 settings, with identical selection masks. Among these cases, changing the padded batch size alone reproduced all 747 changes. At batch 32, switching between padded and packed execution changed none of them. This replay covers only the mismatches.

Across 301,056 comparisons per batch size, regrouping the timed subset versus the full evaluation changed 688, 438 and 6 predictions at batches 1, 8 and 32. Corresponding token-length changes were 15,389, 11,217 and 91. Matching IDs alone cannot remove these numerical effects.

### Shared desktop and supplemental timing

At HMDB51 split 1, seed 0, up to 18 vvp processes were present. CPU and other-process 3D utilization reached 95th percentiles of 67.56% and 2.17%. Other blocks had 3D 95th percentiles below 0.012%. Sparse Fusion 360 samples showed no 3D use during observed trials, but could miss short activity. Windows reported 137 invalid counters across 23,334 samples. This was a shared desktop throughout.

After the sweep, we flagged trial medians over 40% CPU or 5% other 3D load. We repeated all seven methods in the five affected blocks. Median CPU load across those 35 repeats was 6.00%. One student trial fell from 11.79 to 5.57 ms. Substituting the repeats changed no aggregate win direction against fine-only RLT. The primary analysis retains every original observation.

**Evidence.** The archive includes run manifests, source snapshots, new teacher and student weights, raw trials, predictions and checksums. Repeating inference requires the original backbones, UCF101 teachers and datasets. The final chart shows the complete budget sweep.

## Evidence index

- [Full report](SPLIT_V_Three_Datasets_RTX5070.pdf) and [one-page budget chart](sweep.pdf)
- [All comparisons](comparison.csv), [full-set accuracy](accuracy.csv), [paired differences](paired.csv) and [timed-subset accuracy](timed_accuracy.csv)
- [Repeated observations](trials.csv), [per-seed timing](timing.csv) and [per-seed accuracy summary](progress.md)
- [Implementation checks](verification.csv), [batch drift](batch_drift.csv) and [archive replay](archive_replay.csv)
- [System load](load.csv), [trial alignment](trial_load.csv), [supplemental timings](load_repeats.csv) and [sensitivity analysis](sensitivity.csv)
- [Frozen design](design.json) and raw artifacts in the local `runs/rtx5070/lean/` archive

![Accuracy differences and model time by dataset, budget and batch](sweep.png)
