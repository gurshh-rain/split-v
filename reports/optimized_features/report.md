# SPLIT-V on the RTX 5070

**UCF101 split 1 · 29 December 2026 · Optimizing the parallel memoryless selector**

The optimized implementation reduced whole-model time by **1.05% to 13.01%** across all 21 combinations of target and batch size. It reproduced every action, token count and top-1 prediction from the current parallel policy at matching batch sizes.

**The result against RLT depends on the budget.** At the original 36.98% target, RLT retained a latency advantage. At the 50.93% target, optimized SPLIT-V used 0.79% to 4.16% less time per clip than RLT and scored 95.048% versus 95.004% on the full test set. The paired 95% interval allows a loss as large as 0.39 percentage points. This is a promising operating point for independent confirmation. The data do not establish accuracy equivalence or a general advantage over RLT.

![Whole-model cost, selector cost, latency savings and paired accuracy differences](comparison.png)

## Whole-model inference

Each cell is milliseconds per clip from embedding through top-1 classification. Lower is better. Positive savings mean the optimized implementation took less time than the named baseline. The last column counts paired repeats in which the three-seed mean beat RLT.

| Target | Batch | RLT | Current parallel | Optimized | Saved vs current | Saved vs RLT | Wins vs RLT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 36.98% | 1 | 5.8870 | 7.0928 | 6.1701 | 13.01% | −4.81% | 1/5 |
| 36.98% | 8 | 2.1367 | 2.2005 | 2.1563 | 2.01% | −0.92% | 0/5 |
| 36.98% | 32 | 1.9772 | 2.0343 | 1.9954 | 1.91% | −0.92% | 0/5 |
| 50.93% | 1 | 6.2860 | 6.9158 | 6.0244 | 12.89% | +4.16% | 3/3 |
| 50.93% | 8 | 2.5657 | 2.5938 | 2.5456 | 1.86% | +0.79% | 3/3 |
| 50.93% | 32 | 2.4908 | 2.5086 | 2.4708 | 1.51% | +0.80% | 3/3 |

At 50.93%, paired savings over RLT ranged from 0.0304 to 0.4054 ms for batch 1, 0.0183 to 0.0197 ms for batch 8 and 0.0196 to 0.0210 ms for batch 32. Batch 1 varied substantially. A separate pass with synchronization at each stage favored optimized SPLIT-V in 2/3, 2/3 and 3/3 repeats respectively. Small differences on this desktop warrant caution.

[All direct repeat distributions](outer.csv) · [Paired savings and ranges](outer_comparisons.csv) · [Per-seed trials](outer_trials.csv) · [Stage timings](timing.csv)

## Accuracy and token use

The thresholds τ identify RLT settings. The corresponding target fractions and learned policy prices were fixed from training data before evaluation. The two SPLIT-V implementations used the same three trained checkpoints. The table reports their common mean top-1 and the deterministic RLT score on 3,783 videos. Differences are percentage points. Token counts are full-test means per clip.

| τ | Target | SPLIT-V | RLT | Difference | 95% source-group interval | Tokens SPLIT-V / RLT | Faster batches vs RLT |
|---|---:|---:|---:|---:|---:|---:|---|
| 0.8 | 22.85% | 93.083% | 91.462% | +1.621 | +0.845 to +2.425 | 363.4 / 371.8 | None |
| 0.6 | 28.48% | 93.973% | 92.942% | +1.031 | +0.356 to +1.740 | 453.3 / 467.5 | None |
| 0.4 | 36.98% | 94.704% | 94.211% | +0.493 | −0.106 to +1.112 | 586.7 / 609.9 | None |
| 0.2 | 50.93% | 95.048% | 95.004% | +0.044 | −0.392 to +0.470 | 807.3 / 837.6 | 1, 8, 32 |
| 0.1 | 62.91% | 95.083% | 95.400% | −0.317 | −0.613 to −0.027 | 997.2 / 1028.8 | 8, 32 |
| 0.05 | 73.58% | 95.268% | 95.374% | −0.106 | −0.334 to +0.124 | 1166.2 / 1190.3 | 8, 32 |
| 0.025 | 82.77% | 95.295% | 95.215% | +0.079 | −0.088 to +0.260 | 1311.3 / 1326.2 | None |

Optimized SPLIT-V beat RLT on time in seven of 21 combinations. Three of those seven also had a nonnegative full-test accuracy difference, all at τ = 0.2. That target used **3.62% fewer tokens** on the full set and about **2.23% fewer** on the 448 timed videos (800.7 vs 819.0). The measurements compare fixed targets. They cannot isolate speed at identical realized token counts.

At τ = 0.2 individual seeds scored 95.057%, 94.898% and 95.189%. On the smaller 448-video timing sample the paired accuracy difference was +0.149 points for batch 1 and −0.074 for batches 8 and 32. The corresponding video intervals were −0.967 to +1.267 and −1.265 to +1.116. At τ = 0.4 the timing sample showed −0.670 points at all three sizes, with an interval of −1.935 to +0.521. Use the full split for the main accuracy estimate.

Intervals use 2,000 paired bootstrap draws over 707 class/source groups, with a separate video bootstrap. Resampling preserves pairing across methods, seeds and targets. The full-set video interval at τ = 0.2 was −0.326 to +0.441 points. Intervals are pointwise and conditional on the fitted models. There was no prespecified noninferiority margin. The 50.93% result is exploratory within an already evaluated split. No test results were used to retune prices or weights. This run covers UCF101 only.

[Per-seed accuracy](accuracy.csv) · [Full paired estimates](accuracy_comparisons.csv) · [Timed subset](timed_accuracy.csv)

## Where the time went

The new CUDA path shares one contiguous copy of the coarse embeddings and caches BF16 projections for the frozen first transformer block. A fused FP32 kernel reuses the parent norm for four child cosines, retaining the norm clamp. CUDA Graph replay covers the coarse block and policy. Each call refreshes inputs and price and returns an independent mask. Timings include those copies. Replay requires a fixed stream, batch shape and immutable weights. The kernel uses the pinned PyTorch build's private CUDA compilation interface.

The following independent ablation measured the selector from precomputed embeddings on 64 separate training clips at τ = 0.4. It used two warmups, randomized order and five repeats per seed. All learned variants matched the current masks. Units are ms per clip.

| Batch | Current | Coarse only | Cosine only | Both without replay | Both with replay | RLT |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1.7894 | 1.6806 | 1.6324 | 1.5558 | 0.5255 | 0.1946 |
| 8 | 0.2005 | 0.1893 | 0.1887 | 0.1748 | 0.1522 | 0.0505 |
| 32 | 0.1714 | 0.1699 | 0.1410 | 0.1380 | 0.1333 | 0.0505 |

At batch 8, both feature changes saved 12.8% of selector time before replay and 24.1% with replay. An isolated training profile measured coarse computation at 0.0563 → 0.0458 ms and cosine at 0.0305 → 0.0148 ms with contiguous parents already available to the fused kernel. These microbenchmarks cannot be added to predict model time.

In the synchronized test pipeline at τ = 0.4, batch 8 selector time fell **38.1%**, from 0.2726 to 0.1687 ms. RLT took 0.0614 ms. RLT still has the cheaper selector. The whole-model gains include feature work, replay and the downstream effect of token counts. This comparison keeps the memoryless policy fixed and makes no new claim about recurrent SPLIT-V or loop equivalence.

[Selector repeats](ablation.csv) · [High CPU load repeats](busy_ablation.csv) · [Stage breakdown](audit_trials.csv)

## Verification and measurement limits

- **Identity and preprocessing.** Workers returned filenames alongside labels. Both were checked against the ordered manifest. Each video supplied one 16-frame center clip at stride 4 and 224 × 224. The full evaluation used batches of 32 and a final batch of seven. Packed inference used BF16 autocast with FP32 policy computation on a GeForce RTX 5070 under Windows, PyTorch 2.14.1+cu132.
- **Full evaluation.** All 31,141,656 paired region decisions, 79,443 top-1 predictions and 79,443 token lengths matched the current parallel implementation. Both controls reproduced their prior predictions and lengths. A separate same-batch check on the timed clips matched all 11,063,808 region decisions. Changing batch size can change numerics. Relative to batch 32, each learned implementation changed 1,795 decisions at batch 1 and 1,197 at batch 8 out of 3,687,936 each. The changes were identical between implementations. Across repeated trials and all methods, regrouping produced 51 prediction differences from the corresponding full evaluation entries.
- **Separate pre-test checks.** The 512 training clips at batch 16 and a 64-clip subset at batches 1, 8 and 32 showed zero action changes. Maximum absolute errors were zero for coarse outputs, 2.38 × 10⁻⁷ for cosine and 9.06 × 10⁻⁶ for policy logits. On 32 additional training clips and seven synthetic cases, all 819 classifier vector pairs were identical. Checks included zero and small norms, scene changes, repeated requests and price changes. Full classifier vectors were compared only on that smaller set.
- **Timing.** All methods and batch sizes timed the same 448 ordered IDs after two warmup batches. Seeds, target order, batch order and variant order were interleaved or randomized. Each direct pass synchronized CUDA at the outer model boundaries. Separate stage passes also synchronized between components. Video decode, host transfer, normalization, loading and graph setup were excluded. Results are means of per-seed medians. Repeat ranges use the across-seed mean for each repeat. Three to five repeats support descriptive comparisons only.
- **Completeness.** All 483 direct passes matched their 483 staged counterparts on predictions and lengths. The 105 primary direct measurements are embedded in their staged JSONs. The other 378 have separate JSONs. No same-setting repeat drift was observed. An initial training profiler invocation had a shape error and was corrected before measurement. Its log is retained alongside the successful run.
- **Shared desktop.** The first ablation ran with 62.5% median CPU load and was repeated at 4.9%. Median CPU load during main timing and direct confirmation was 6.23% and 5.51%. The 95th percentiles of recorded other-process GPU engine activity were 0.022% and 0.023%. One invalid counter was omitted in 566 of 781 confirmation samples, so activity may be understated. Fusion 360 registered zero 3D activity in 2,245 valid samples covering all measurement windows. Roughly one-second sampling can miss brief bursts. The GPU was shared and sub-percent differences may reflect contention.

[Action audit](decisions.csv) · [Prediction checks](accuracy_parity.csv) · [Load summary](load.json) · [Load by trial](trial_load.csv) · [SHA-256 manifest](sha256.txt)

The evidence archive includes the chart, tables, per-clip arrays, timing records, monitoring logs and supporting code. The source files require the existing project, original checkpoints, previous study records and UCF101 data. The archive omits weights and videos.
