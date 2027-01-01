# Guarded token allocation on the RTX 5070

[Seven-page report](SPLIT_V_Motion_5070.pdf) · [Paired results](statistics/paired.csv) · [Timing](timing/summary.csv) · [Reproduction](#reproduction)

**Keep the original adaptive student as the default.** The opt-in candidate reduces quiet-clip token use, mostly by substituting coarse refreshes for splits. HMDB51 and SSv2 lose accuracy. The high-camera UCF101 gap persists. No test-set choice among competing policies was made.

| Dataset | Calm clips¹ | Calm tokens RLT / prior / new | Calm top-1 change vs prior, pp [95% CI] | Overall tokens prior → new | Overall top-1 prior → new | Overall change, pp [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| UCF101 | 814 | 538.3 / 684.3 / 628.3 | −0.076 [−0.264, +0.103] | 744.6 → 732.6 | 94.450 → 94.436 | −0.014 [−0.056, +0.027] |
| HMDB51 | 1,157 | 633.8 / 762.2 / 711.1 | −0.369 [−0.565, −0.180] | 817.9 → 805.1 | 74.247 → 74.148 | −0.100 [−0.150, −0.053] |
| SSv2 | 6,048 | 483.6 / 678.3 / 598.4 | −0.457 [−0.580, −0.329] | 730.3 → 710.8 | 61.581 → 61.469 | −0.112 [−0.143, −0.081] |

¹ Full B64 evaluation. HMDB51 counts test appearances across splits. The activity screen uses training-derived cutoffs and protects sustained small changes and large abrupt changes. Only 588/1,191 UCF101 low-camera clips, 753/1,783 HMDB51 still appearances and 4,476/9,642 SSv2 low-camera clips meet the calm definition. All 58,137 changed masks in 473,157 clip × seed × budget observations were on eligible clips. There were 24 top-1 flips at identical masks. Changing the surrounding packed shape can alter BF16 rounding.

## Findings

* Calm token reductions versus prior were 8.18%, 6.70% and 11.78%. The guarded candidate still used 16.74%, 12.20% and 23.73% more tokens than RLT on those clips, with +1.36, +4.76 and +8.75 pp higher top-1. Some of this apparent excess buys accuracy. For the strictest SSv2 group, a 15.90% token reduction cost 0.72 pp.
* On moving-camera UCF101, the prior gap versus RLT was −0.702 pp and the new gap was −0.710 [−1.254, −0.213]. HMDB51 moving was +0.524 [+0.162, +0.901] and SSv2 high was +1.571 [+1.273, +1.860]. For the 880 UCF101 high-camera clips that were also busy, the new gap was −1.01 pp. The other 348 were near parity. The UCF101 training screen tested ±10 split decisions at fixed cost, a one-unit reuse penalty if any child changed, half a unit per changed child, and combined extra coverage and change priority. None maintained top-1 on both busy groups.
* Reducing the quota everywhere on the low branch would disregard activity. On HMDB51 training clips, a proportional 20% cut on eligible clips across all targets lost 0.164 pp overall. Preserving coverage lost 0.126 pp. Protecting the smallest targets and persistent single-child motion produced a +0.052 pp training estimate, but this did not transfer. Every pooled HMDB51 and SSv2 improvement claim must account for the evaluation losses.
* Of 18 nominal targets the candidate cut mean tokens at 14 and tied at four. Top-1 fell at 11, rose at two and tied at five relative to the untouched student. Six intervals were wholly negative. Against optimized RLT, all 18 used fewer tokens on average, ten had higher top-1 and eight had lower top-1. Across the full grid the candidate is a trade-off.

## Matched GPU timing

| Batch | RLT ms/clip | Prior ms/clip | New ms/clip | Saved vs prior | Saved vs RLT | Faster targets vs prior / RLT | Paired wins vs prior / RLT |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.980 | 2.728 | 2.730 | −0.03% | 31.76% | 8/18 · 18/18 | 135/288 · 288/288 |
| 64 | 1.522 | 1.366 | 1.341 | 1.56% | 11.57% | 15/18 · 18/18 | 242/288 · 285/288 |

Windows WDDM, RTX 5070, driver 610.88, PyTorch 2.14.1+cu132, BF16 autocast. The primary RLT is rapid_rlt at B1 and fused_rlt at B64. Direct CUDA-synchronized wall times include embedding, routing, gathering, packing, transformer and argmax, starting with normalized GPU-resident frames. Decode, transfers, normalization and graph setup are excluded. The new cohort uses a seeded subset of 128 from the original 448 measured IDs per split, identical across methods, seeds and both batches, with two separate warmup batches. Within each target the method order was randomized three times. One additional stage-synchronized pass per method measured component costs separately. The ratios use target-level times after averaging per-seed and per-split medians. They are not ratios of the displayed cross-target means.

At B1 selection rose from 255.9 to 281.6 µs per clip, almost offsetting transformer savings. At B64 selection rose from 28.0 to 29.2 µs, with the transformer falling from 1,261.8 to 1,235.5 µs. The small B1 net difference and failed accuracy criterion do not justify another specialized kernel. All three current methods' direct and staged predictions, token lengths and masks matched on repeated measurements. All available timed-to-full mask and length comparisons matched. Batch regrouping produced three prior and four candidate B64 prediction changes. B1 candidate outputs cover the timed subset only. Use the full B64 results for accuracy.

The desktop was shared. All 1,728 direct trials had overlapping one-second WDDM intervals, 944 lacked a timestamp inside the trial, and 16 overlapped an invalid counter reading. The largest reported other-engine reading in overlapping intervals was 2.02%. The sampling cannot rule out brief contention. No trial was discarded. The small latency changes need confirmation on an independent machine.

## Interpretation

The baseline is the refitted adaptive student (`flux`). Separate controls include the older recurrent policy, one-budget compact student (`quota`) and original student with two quotas (`adaptive`). This comparison uses the current CUDA methods that were in the working tree at `a5d728a`. Those methods and the December [adaptive report](../flux_study/report.md) are included with this study. The manuscript used for verification is the January 1 revision of main.pdf (SHA-256 `16ae6fbae55765e644e8e256f78246006e4316cf94a36e1dcf745d948080e264`). The repository's older manuscript describes a different version. The working copy of the paper was not replaced.

* The 60 full-output archives matched their digests, ordered clip IDs, labels, model locks and target grids. The 6,912 primary timing records used the original 448 matched identities per split. The archived comparison had lower mean token counts and model time at 72/72 dataset × target × batch combinations. All eight Table 5 camera rows and paired intervals reproduce at B64. The two claims concern different populations.
* Frozen VideoMAE ViT-S, 16 frames, centre crop at 224 × 224. UCF101 uses split 1 test at stride four and a common backbone across three policy seeds. HMDB51 uses all three test splits at stride four. SSv2 uses 16 evenly spaced frames from the official validation set. HMDB51 and SSv2 use their original seed-specific backbones. All comparisons retain the nominal targets. The original UCF101/HMDB51 thresholds are 0.8, 0.6, 0.4, 0.2, 0.1, 0.05 and 0.025. SSv2 uses 25%, 40%, 60% and 80%. Realized tokens differ. Both paths still embed all 1,568 fine positions.
* Camera groups follow the original [strata](../../checks/camera_audit.py). UCF101 and SSv2 use thirds of the training distribution of median global affine displacement. HMDB51 uses the supplied camera labels. One unavailable UCF101 motion estimate is included overall and excluded from camera groups. Low camera displacement alone is insufficient to identify little foreground action.
* For activity we use the existing, unlogged CUDA patch-difference signal. Count changes above 0.4 over 7 transitions × 196 patches. The **calm** proxy requires a total at or below the split's training 35th percentile, fewer than 24 changes at the busiest spatial region, fewer than 80 changed patches at any transition, and no child exceeding 0.8 in six or more transitions. **Quietest** further requires at most 137 changed positions and 39 on any transition. **Localized** requires no more than the training median total and either local persistence condition. **Burst** requires at least 80 changed patches on one transition accounting for at least a third of total activity. **Busy** starts at the training 70th percentile. These are overlapping activity proxies. They cannot identify every small action or camera cut. The class table uses dataset action labels.
* The original motion score counts target-threshold changes plus four times the busiest region's count. It selects one of two fixed quotas at a training median, then fills that quota exactly. A ±10% threshold check counts switches without predicting accuracy for an unmeasured rule. Zero changed children is a diagnostic for a potentially redundant region. It can also mark useful static appearance. All 392 regional decisions still use 0/1/4 new tokens for REUSE/COARSE/SPLIT, with 49 initial updates required.
* The new third quota applies only on the original lower branch of calm clips, and only when 196 plus target-threshold changes fits in 80% of that lower quota. Targets below 30% keep their quotas. UCF101 and HMDB51 targets from 30% up to 45% trim 10% proportionally. Other eligible targets trim 20% while retaining as many active regions as possible by replacing fine splits with coarse updates. Feasible integer counts use the existing allocator. Upper bounds, prices, student scores, transformer weights and CUDA ranking/packing kernels stay fixed. Singleton batches use exact replay. At B64 the candidate runs the existing fused transformer directly to avoid enumerating the much larger three-tier graph bank. The measured difference combines routing, token mix and dispatch.
* Development uses 512 calibration clips per split plus 512 other training clips for UCF101 and SSv2 or 128 reserved training clips on each HMDB51 split. It compares stronger reuse with preserving spatial coverage, both budgets and their combinations with coverage changes. UCF101 used all three seeds. The other development probes used seed 0. The locked rule uses training results only. The scheduled and guarded development rows recombine separately measured per-clip outputs, so they are estimates. Full prediction and timing use the actual implementation. A video crossing HMDB51 splits is handled under its original split assignment. There was no test-set search for the best combination.
* At B64 the UCF101 moving-camera gap was negative in each of the 21 original target × seed cells. Already 88.96% of high-camera decisions used the upper quota, accounting for 176 of 181 net errors. Fixed-cost coverage, detail, change-biased ranking and combined variants were checked on training data against labels and the all-token output. Neither moving the median alone nor relaxing the upper bound is justified by these comparisons. The new policy retains the upper branch. No claim of solving moving-camera accuracy is warranted.
* We use equal seed, split and target weights and 2,000 paired cluster bootstrap draws conditional on seeds 0, 1 and 2. The sampling unit is the source group on UCF101, a video shared across splits on HMDB51 and a clip on SSv2. All intervals are pointwise, including token-difference intervals. The original evaluation sets were used in prior research. A confidence interval crossing zero does not establish no loss.
* Teacher (`lean`), one budget and no-refit controls use the same B64 archive. The older HMDB51/SSv2 per-frame, recurrent teacher (`splitv`) and no-reuse arrays have verified identities, backbones and target grids at B16. They are contextual accuracy comparisons, without matched latency. Earlier UCF101 per-frame results use another backbone or lack matched identifiers and a comparable grid. The original no-reuse accuracy arrays lack IDs. The legacy interventions cannot isolate the causal effect of reuse in the current student.

## Reproduction

From the repository root use the existing Windows CUDA environment and locked runs. The raw-data protocol, fitted weights, snapshots, historical timing and prediction trees under `runs/` and original data under `data/` are required for rerunning inference. These local dependencies are excluded from Git. All predictions are separate from training and calibration. The original model and evaluation files remain unchanged. The decoder restores missing temporary chunks only after matching the previous checksums.

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python -m checks.motion_cache
python -m checks.motion_features
python -m checks.motion_camera
python -m checks.motion_pilot
python -m checks.motion_rank
python -m checks.motion_lock
python -m checks.motion_development
python -m checks.motion_eval
python -m checks.motion_timing run
python -m checks.motion_timing summarize
python -m checks.motion_audit
python -m checks.motion_stats
python -m checks.motion_release
```

The selection lock rejects a changed configuration. Use a separate clean output tree for a new experiment. With the original study locally available, the published lock can be copied from this folder to `runs/rtx5070/motion/locked.json` after restoring the pixels to run the frozen policy without recalibrating it. Evaluation and timing resume only verified outputs. For audit of numerical results alone, the following needs just Python and NumPy.

```python
from pathlib import Path
import numpy as np

for path in sorted(Path("reports/motion_study/clips").glob("*.npz")):
    with np.load(path, allow_pickle=False) as run:
        for group in ("overall", "calm", "moving" if "moving" in run else "high"):
            mask = run[group]
            for name in ("flux", "candidate", "fused_rlt"):
                i = run["families"].tolist().index(name)
                top1 = run["correct"][:, i][..., mask].mean() * 100
                cost = run["tokens"][:, i][..., mask].mean()
                print(path.stem, group, name, int(mask.sum()), top1, cost)
```

Average the three HMDB51 split means equally. The clip arrays use the original ordered evaluation index, dense source-cluster IDs, class labels, camera and activity masks. Correctness and tokens have axes seed × family × target × clip. Other per-method fields use seed × target × clip. Full local IDs and masks stay under `runs/rtx5070/motion/<split>/seed<seed>/`.

## Tables and evidence

- [Prior comparison](../flux_study/matched.csv), [decision lock](locked.json), [evaluation digests](evaluations.csv) and [clip arrays](clips/index.csv)
- [Training ablations](development.csv), [combined and per-budget probes](development_by_target.csv) and [UCF101 ranking test](ranking.csv)
- [Counts](statistics/counts.csv), [paired accuracy and token intervals](statistics/paired.csv), [seed estimates](statistics/seeds.csv)
- [Per-split, seed, target, action and camera diagnostics](audit/groups.csv), [class results](audit/classes.csv)
- [Timing summary](timing/summary.csv), [targets](timing/targets.csv), [seeds](timing/seeds.csv), [repeat/load records](timing/repeats.csv), [timed versus full predictions](timing/identity.csv)
