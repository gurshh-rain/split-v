# Parallel memoryless SPLIT-V on the RTX 5070

**UCF101 split 1 · 29 December 2026 · 3,783 test videos · 3 policy seeds · 7 fixed targets**

Parallel execution preserved every observed decision and prediction of the serial memoryless policy under matched conditions. At batch 8 and τ = 0.4 it cut whole-model latency by **31.5% against recurrent SPLIT-V** and **26.2% against serial memoryless SPLIT-V**. RLT finished 0.060 ms per clip sooner. The parallel model's full-test top-1 was 0.49 percentage points higher than RLT's at this target, with uncertainty that depends on how related videos are grouped.

**No matched target demonstrated a consistent speed and accuracy win over RLT.** The seven-target timing sweep favored RLT on aggregate time at all 21 batch-size/target combinations. The smallest gaps are within the scale of shared-desktop variation. These are results for this implementation and these weights on UCF101. They do not establish equivalent accuracy to the recurrent policy, performance on HMDB51 or Something-Something V2, or an isolated-hardware latency ranking.

![Whole-model and selector timings, implementation ablation, and paired top-1 gaps](comparison.png)

## Timing at the original target

All times are milliseconds per clip. The whole-model measurement runs from embedding normalized GPU inputs to top-1, with explicit CUDA synchronization at the outer boundaries. Token packing still includes its native synchronization. Selection is the independently synchronized selector stage, including all policy inputs, inference and mask construction. Input decoding, CPU-to-GPU transfer and normalization are excluded from both. The two time columns come from separate passes.

| Batch | Method | Whole model | Whole-model repeat means, in order | Selector |
|---:|---|---:|---|---:|
| 1 | RLT | 5.985 | 5.985, 5.898, 6.984 | 0.291 |
| 1 | Recurrent SPLIT-V | 13.712 | 13.712, 13.069, 15.322 | 8.325 |
| 1 | Serial memoryless | 12.119 | 12.065, 11.904, 12.937 | 6.520 |
| 1 | Parallel memoryless | 7.168 | 6.971, 6.959, 7.589 | 1.893 |
| 8 | RLT | 2.152 | 2.829, 2.152, 2.146 | 0.062 |
| 8 | Recurrent SPLIT-V | 3.231 | 3.565, 3.201, 3.169 | 1.098 |
| 8 | Serial memoryless | 2.997 | 3.532, 2.983, 2.969 | 0.939 |
| 8 | Parallel memoryless | 2.212 | 2.738, 2.209, 2.206 | 0.279 |
| 32 | RLT | 1.979 | 1.979, 1.978, 1.981 | 0.054 |
| 32 | Recurrent SPLIT-V | 2.297 | 2.324, 2.276, 2.280 | 0.421 |
| 32 | Serial memoryless | 2.205 | 2.227, 2.205, 2.190 | 0.342 |
| 32 | Parallel memoryless | 2.034 | 2.035, 2.034, 2.034 | 0.175 |

Each estimate averages the three per-seed medians. RLT has a single deterministic setting per target. Each repeat column averages seeds within that repeat, so its median can differ from the estimate. The three repeats show observed spread. They are insufficient for a tight timing confidence interval. No repeats were dropped.

The full sweep separately synchronized embedding, selection, assembly and transformer inference. At batch 8 and τ = 0.4, these stages totaled 2.361 ms for parallel versus 2.230 ms for RLT. Parallel selection itself cost 0.217 ms more. Faster downstream work recovered only part of that gap. Parallel beat recurrent SPLIT-V at all 21 stage-timed points by 5.8–45.3%. The direct outer-boundary check covered τ = 0.4 at every batch size.

[Direct measurements](direct.csv) · [All staged results](timing.csv) · [Paired comparisons](timing_comparisons.csv) · [Per-trial ledger](audit_trials.csv)

## Accuracy and token budgets

Each video contributed one deterministic 16-frame, stride-4, 224 × 224 center clip. The full accuracy pass used batch 32 with a final batch of seven. The common frozen backbone ran with BF16 autocast, and both learned policy cores used FP32. All methods used packed inference. Only the accuracy pass shared embeddings. The timing passes recomputed all required features for each method.

The original training-calibrated prices were locked for each seed. The target fractions were 0.2285, 0.2848, 0.3698, 0.5093, 0.6291, 0.7358 and 0.8277 for descending τ. Checking the original 512 training clips on CUDA gave maximum absolute deviations of 1.46 tokens from target for recurrent SPLIT-V, 0.96 for memoryless and 0.41 for RLT, rounded up. No test clip supplied a price, weight update, threshold adjustment or selected seed.

| τ | RLT top-1 | Recurrent top-1 | Both memoryless | Parallel − RLT, pp | Paired 95% interval by source group |
|---:|---:|---:|---:|---:|---:|
| 0.8 | 91.46% | 93.23% | 93.08% | +1.62 | +0.85 to +2.42 |
| 0.6 | 92.94% | 94.11% | 93.97% | +1.03 | +0.36 to +1.74 |
| 0.4 | 94.21% | 94.52% | 94.70% | +0.49 | −0.11 to +1.11 |
| 0.2 | 95.00% | 95.10% | 95.05% | +0.04 | −0.39 to +0.47 |
| 0.1 | 95.40% | 95.37% | 95.08% | −0.32 | −0.61 to −0.03 |
| 0.05 | 95.37% | 95.36% | 95.27% | −0.11 | −0.33 to +0.12 |
| 0.025 | 95.22% | 95.31% | 95.29% | +0.08 | −0.09 to +0.26 |
| Equal-weight mean | 94.23% | 94.72% | 94.64% | +0.41 | +0.11 to +0.72 |

At τ = 0.4, the paired 95% video interval against RLT was +0.04 to +0.97 pp. Grouping related videos widened it across zero. Against recurrent SPLIT-V the gap was +0.19 pp with a group interval of −0.14 to +0.50. Averaged over seven targets, the recurrent comparison was −0.08 pp with a group interval of −0.24 to +0.08. At τ = 0.1 the point estimate was lower than both controls. No noninferiority margin was specified, so an interval containing zero does not establish equal accuracy.

The original target allows 579.85 of 1,568 tokens per clip on training data. Full-test means were 586.70 memoryless, 592.99 recurrent and 609.93 RLT. On the 448 timed clips at batch 8 the means were 580.33, 585.67 and 590.54, respectively. Equal training targets therefore gave different realized compute. The timing subset also gave a different top-1 ranking at τ = 0.4, with memoryless at 95.09% and RLT at 95.76% at each batch size. Its paired video gap was −0.67 pp with a 95% interval of −1.93 to +0.52. The full test set is the primary accuracy estimate.

Intervals use 2,000 paired bootstrap draws over videos or 707 class/source groups, keeping methods, seeds and budgets together within each resampled unit. Groups are weighted by the sampled number of clips. Intervals condition on these trained checkpoints. They exclude retraining variability and are pointwise across budgets. This previously studied split is not a fresh external validation set.

[Per-seed accuracy](accuracy.csv) · [Both uncertainty estimates](accuracy_comparisons.csv) · [Timed cohort only](timed_accuracy.csv)

## Isolating the implementation changes

The new opt-in `SplitVPolicy.parallel_mode(inputs, mu)` accepts evaluation-mode checkpoints trained with `--no-memory`. It retains adjacent-slot feature differences, spatial attention over 49 regions within each slot, the zero-state GRU transform and the first-slot REUSE prohibition. Folding the eight slots into the batch leaves clips and slots isolated. The recurrent policy retains its original walk. No retraining or change to the saved weights was required.

The ablation used a disjoint 64-clip training sample and precomputed inputs. Each method used two warm-up calls, five randomized repeats per seed and synchronized wall timing. All six implementations agreed on actions at seven prices, three seeds and three batch sizes. The table reports **policy core only** at τ = 0.4, excluding feature extraction, final token-mask construction and the video backbone.

| Implementation | Batch 1 | Batch 8 | Batch 32 | Batch 8 repeat range |
|---|---:|---:|---:|---:|
| Existing serial path | 6.313 | 1.299 | 0.176 | 1.054–1.509 |
| Serial control using the ablation helper | 6.361 | 1.393 | 0.169 | 1.261–1.502 |
| Cache cost and mask | 5.942 | 1.311 | 0.164 | 1.198–1.461 |
| Also remove unused history work | 4.830 | 1.068 | 0.128 | 0.919–1.105 |
| Also broadcast a scalar price | 5.154 | 1.099 | 0.127 | 0.993–1.170 |
| Also batch slots | 1.018 | 0.191 | 0.049 | 0.164–0.194 |

The closest serial control already caches constants, skips history and broadcasts the price. Batching the slots reduced the remaining core time by a factor of **5.76× at batch 8**, including the associated batched masking, allocation and action selection. The existing loop to deployed parallel path was **6.81×** for the combined core change. The 0.939 to 0.279 ms reduction for the complete selector is a different measurement. Small adjacent changes in the ablation are sensitive to noise and the order of the controls. The scalar price alone did not consistently help.

[Ablation distributions](ablation.csv) · [All 270 ablation measurements](ablation_repeats.csv)

## Audit of identity, decisions and outputs

- **Identity.** The original evaluation recorded labels from the loader and IDs from its manifest. The independent audit checked the exact loader source hashes, ordered six-worker delivery, default collation, sequential sampler, no dropped tail and index-to-filename mapping. All 3,783 scheduled filenames and the 512-video timing subset matched the reference in order. This verifies the loader contract. The original worker output did not carry per-frame hashes or IDs.
- **Full test.** All 31,141,656 paired region decisions matched, as did all 79,443 token counts and top-1 predictions across 21 seed/target pairs. The saved full pass records top-1, lengths and mismatch counts. It does not retain every classifier vector.
- **Separate edge checks.** Another 32 fitting clips and seven synthetic clips covered constant black, white and gray, a hard cut, alternating frames and two checkerboard patterns. All 2,457 paired classifier vectors matched exactly, including partial batches. Guard checks rejected recurrent and training-mode calls. Zero-head ties, extreme prices, per-clip prices and disabled REUSE passed. The initial 32-clip check also tested isolation by perturbing one slot.
- **Matched timing cohort.** All 11,063,808 audited decisions matched between implementations at the same batch size. The maximum observed policy logit error there was 3.34 × 10⁻⁶. The saved timing predictions and lengths were stable across repeats, and every direct check agreed with its staged pass. No batch size substituted a different measured clip.
- **Changing batch size.** Relative to batch 32, both paths changed 1,795 of 3,687,936 actions at batch 1 and 1,197 at batch 8. In an independent 64-clip fitting check, holding inputs fixed removed all differences. Recomputing the coarse parent features alone reproduced the counts of 250 and 167 changes. This localizes sensitivity on that sample without establishing universal bitwise equivalence. Across all 70 settings and 448 clips, each repeat had 23 top-1 differences at batch 1 and 10 at batch 8 versus the corresponding full-pass entries. Batch 32 had zero prediction differences. One tail video, `v_YoYo_g06_c04`, used 581 tokens in the final seven-clip batch versus 577 in a full batch for both memoryless implementations at seed 2, τ = 0.6.

[Full-pass parity](accuracy_parity.csv) · [Decisions by batch](decisions.csv) · [Timing replay parity](timing_parity.csv)

## Shared-desktop load and reproducibility

The RTX 5070 used driver 610.88 and the project environment's PyTorch 2.14.1+cu132 runtime. The CUDA Toolkit 13.5 installation overlapped the untimed accuracy and audit period. Isaac Sim extraction was in progress during some untimed diagnostics. Before the timed jobs, the installer processes had exited and all 163,917 extracted paths and sizes matched the archive. No Isaac Sim launch was part of this study.

Each staged trial discarded exactly two warm-up batches from the excluded 64-clip prefix and measured the same ordered 448 IDs. Methods were randomized within each target, and target order was randomized per repeat. Batch sizes ran in order 8, 1, 32, so changes in desktop load can affect comparisons between batch sizes. All 630 independent trial JSONs passed checks of IDs, labels, token counts, predictions and summed durations. The 90 additional direct passes at τ = 0.4 used their own two warm-up batches.

**This was a shared desktop.** One-second Windows samples of other processes on the active 3D engine had median, 95th percentile and peak of 11.15%, 19.73% and 32.75% during the ablation window. During the matched study these were 0.005%, 12.04% and 20.47%. The staged batch-8 trials had median external activity of 10.68%. Some per-process counters were invalid and excluded in 96/99 ablation samples and 2,045/2,108 matched samples. Aggregate figures can undercount activity. Sampling cannot resolve individual millisecond launches. Device-wide NVML utilization, process counters, processor activity and disk activity are retained separately.

At batch 8, the first direct repeat favored parallel by 0.091 ms with estimated external activity of 14.6% during RLT and 11.2–12.8% during parallel. The next two, with much lower recorded activity, favored RLT by 0.057 and 0.060 ms. This supports caution about small differences. No post-hoc correction or selective removal was applied.

Fusion was open. Dedicated monitoring began at 02:45:19 local time, after the ablation and part of the first timing block. It covered 690 complete and one partial window out of 720 staged/direct windows. The first 29 were uncovered. Three of 2,047 samples showed nonzero Fusion 3D activity, peaking at 0.625%. They intersected four staged batch-8 windows at τ = 0.1. Earlier Fusion rendering cannot be ruled out or quantified. A resident process or GPU memory allocation does not establish active rendering.

[Load summary](load.json) · [Per-window attribution](trial_load.csv) · [Vector figure](comparison.pdf)

## Next engineering decision

Keep this as an opt-in fast path for the memoryless weights. At batch 8 the complete selector still takes about 4.47× RLT's selection time. Profile the coarse pass, cosine features and mask creation separately on fitting clips, then compare a fused or graph-captured implementation against an equally optimized RLT baseline. Recheck decision parity before another locked evaluation. An independent dataset and a prespecified accuracy margin would be needed to support a general no-loss claim.

The accompanying ZIP contains raw observations, per-clip arrays, source files for this change and SHA-256 checksums. The source snapshot is an overlay for the existing project and its local checkpoints and data. It excludes videos and model weights. Run the CPU analysis from the project root with `python -m checks.parallel_stats all` and `python -m checks.parallel_review`. The raw files belong under `runs/rtx5070/parallel`. Earlier prerequisite records are in the existing RTX 5070 study.
