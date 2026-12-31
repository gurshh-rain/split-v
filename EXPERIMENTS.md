# Experiment log

## Camera motion and the batch-64 extension

The [camera-motion audit](reports/rapid_study/camera.csv) pairs predictions by video ID using the original training cutoffs on UCF101 and SSv2 and the official HMDB51 camera tags. Against accelerated RLT the compact fixed policy averaged -0.473 points on 1,228 high-motion UCF101 clips, +0.769 on 2,624 distinct moving-camera HMDB51 videos and +1.737 on 7,452 high-motion SSv2 clips. Mean token use was 24.1%, 9.1% and 14.5% lower, respectively. The UCF101 change from the recurrent study was -0.012 points with a paired 95% interval of [-0.534, 0.519]. Camera results are descriptive and have unequal realized budgets. Run `python -m checks.camera_audit rapid` on the local archives.

The batch-64 extension uses the earlier frozen weights and budgets. The initial training-only check caught a 32-clip limit. The accelerated gather now includes preceding clips beyond the first 32 lanes. Each split and seed checks coverage, packing and logits against reference operations before full evaluation. Timing uses two distinct warmup batches and seven measured batches, preserving all 448 measured identities. The classifier uses the same eager execution as batch 32. The original packer is available at revision `04da172`. The extension saves its own outputs under `runs/rtx5070/batch64`.

## Five policy optimizations on the RTX 5070

30 December 2026. Three seeds on UCF101 split 1, all HMDB51 splits and SSv2 validation. The [frozen protocol](runs/rtx5070/rapid/design.json) covers seven methods, 18 training targets across datasets, batches 1, 8 and 32, and three randomized repeats on the same 448 IDs per split. Each of the 6,048 primary JSON files contains direct model timing and a separately synchronized breakdown. See the [local report](../rapid_study/report.md) and [paired comparisons](../rapid_study/comparison.csv).

The primary variable-count student took 2.94% longer on average than accelerated RLT. The secondary fixed-count student saved 11.21% and was faster in 47 of 54 settings. Seventeen passed the repeated speed and paired accuracy checks against accelerated RLT. Two also passed against the previous full memoryless policy's accuracy, both on SSv2 at 25%. They used 392 tokens versus 370.5 on average. The smaller timed cohort lost accuracy against previous SPLIT-V there. No candidate met the all-budget objective. Substituting 112 supplemental trials for blocks with missing or elevated desktop-load readings left the decisions unchanged.

The saved analyses can be regenerated from the repository root with the project interpreter and the local run archives. The study retains separate [full-set mask](../rapid_study/verified_masks.csv) and [batch regrouping](../rapid_study/batch_drift.csv) checks.

```powershell
& $py -m checks.rapid_stats
& $py -m checks.rapid_summary
& $py -m checks.rapid_audit
```

## 2026-12-26 · RTX 5070 preflight

**Scope.** These preflight checks establish GPU execution, mixed-token assembly and real video ingestion. Keep them separate from accuracy, timing and training results. The upstream manuscript's accuracy and Apple timings are external results.

[Structured record](records/2026-12-26.json) · [Environment and commands](SETUP.md) · [Research interpretation](RESEARCH.md)

### Data verification

The [dataset audit](checks/ucf101.py) checked class IDs and train labels, unique file paths, equality between each official split's union and the extracted files, and absence of shared class/group prefixes across each train/test boundary. PyAV decoded 13,320 videos with 2,483,297 frames total (29–1,776 frames per video). No decoder error or frame flagged corrupt interrupted the audit. This tests decodability and split integrity, without evaluating a model on test data.

| Official split | Train | Test | Shared groups |
| --- | ---: | ---: | ---: |
| 1 | 9,537 | 3,783 | 0 |
| 2 | 9,586 | 3,734 | 0 |
| 3 | 9,624 | 3,696 | 0 |

### Model and device checks

The Kinetics weights matched their Hub SHA-256. The downloaded configuration lists 16 heads for width 384. Upstream uses six heads of width 64. Both comparisons use that override. Agreement establishes equivalence under the chosen configuration. Confirm the original training configuration separately.

| Check | Maximum absolute logit difference | Interpretation |
| --- | ---: | --- |
| Upstream all-fine vs Hugging Face, CPU FP32 | 3.43 × 10⁻⁷ | Passed the 10⁻⁴ bound |
| Upstream padded vs separate clips, CUDA FP32 | 1.67 × 10⁻⁶ | Passed the 10⁻³ bound, run lengths and coverage passed |
| All-fine vs Hugging Face, CUDA FP32, real clip | 1.55 × 10⁻⁶ | Same top class 308 |
| Padded vs separate, CUDA FP32 | 4.77 × 10⁻⁶ | 492 and 1,317 tokens |
| Padded vs separate, CUDA BF16 autocast | 0.046875 | Single-case diagnostic threshold 0.125 |
| Change clip 2 only, inspect clip 1 | 0 in both precisions | No effect observed in this tested direction |
| All-fine BF16 vs FP32, CUDA | 0.03794 | Same top class on this clip |

The original [self-check](splitv/video_vit.py) uses seed 0 and two synthetic clips. It moves the model to CUDA after the first reference comparison. [The additional check](checks/cuda.py) runs both models on CUDA, uses the deterministic centre crop of `splitv/test.mp4` and its time reversal, and seeds the mixed masks with 0. Both masks cover exactly 1,568 fine cells. The newly introduced run-length and ZeroMLP weights start at zero. This exercise cannot verify learned reuse behaviour. Check richer masks, both isolation directions, real Stage A weights and gradients before accepting a packed implementation.

The separate DeiT-S image plumbing check used seed 0, random weights and synthetic inputs on CUDA. Max differences were 7.60 × 10⁻⁷ vs timm all-fine and 1.85 × 10⁻⁶ for the 6/36-split batch vs individual inputs. It says nothing about Imagewoof accuracy. A BF16 32 × 32 ones matrix product returned 32. CUDA torchvision NMS and an event pair also executed.

### Inference memory on training data

[Smoke run](checks/ucf_smoke.py) used the first 16 indices from `np.random.default_rng(0).permutation(9537)`, official split 1 training only, stride 4, centre clip and crop, PyAV decoding, and the pretrained **400-class** model. Each row is one full-token forward with BF16 autocast and no gradients. The peak counter resets after input preparation. Reserved memory includes allocator history within the process. These figures exclude display use, driver allocations and other processes.

| Batch | Peak allocated MiB | Peak reserved MiB |
| ---: | ---: | ---: |
| 1 | 154.82 | 180 |
| 2 | 186.99 | 248 |
| 4 | 252.21 | 416 |
| 8 | 384.15 | 740 |
| 16 | 647.73 | 1,384 |

The first two clips were LongJump and Hammering. Both produced finite logits with all-coarse (392 each), random and entropy splitting at k = 12 (680 each), RLT at τ = 0.4 (1,040 and 242) and the combined RLT/entropy rule at the same threshold and k (581 and 131). These masks exercise distinct paths. Their unequal budgets preclude a direct performance comparison.

For the two RLT clips, 1,282 valid tokens occupy 2,080 padded positions. The 798 extra positions account for 38.4% of the padded batch. A hypothetical packed kernel would face different work and launch costs. The padding percentage cannot predict a wall-clock gain.

### FLOP discrepancy resolved

Upstream prints two CPU counts without asserting equality. The default counter omitted the two attention matrix products in each block on this build. [The independent check](checks/flops.py) forced the math SDPA backend only for a second count, verified matching logits, and exposed `aten.bmm`. No model or benchmark backend was changed.

| Tokens | Default count, G | Added attention products, G | Math count = formula, G |
| ---: | ---: | ---: | ---: |
| 392 | 19.537408 | 2.832335 | 22.369743 |
| 1,568 | 69.478985 | 45.317358 | 114.796343 |

For sequence length N, width d = 384 and L = 12 layers, QKᵀ and AV each require N²d multiply-accumulates per layer. Counting two operations per multiply-accumulate gives **4LN²d**. That equals each missing term exactly. This convention counts the principal matrix and convolution work. It excludes padding, softmax, normalization, memory traffic, control flow and selector work in the backbone formula. For a distribution of lengths, average the per-clip formula. Applying it once at mean N misses the variance term.

### Attention backends

- Masked SDPA succeeded for BF16 input [1, 6, 448, 64] with 392 valid keys. PyTorch Profiler reported `aten::_scaled_dot_product_efficient_attention` and `aten::_efficient_attention_forward` and six CUDA events. This verifies one shape. Backend dispatch can vary with masks and precision.
- Native `varlen_attn` with [448, 6, 64], offsets [0, 192, 448] and max length 256 raised `USE_FLASH_ATTENTION was not enabled for build.` The installed `torch/nn/attention/varlen.py` selects cuDNN only for capability majors 9 and 10 here. Major 12 reached the unavailable Flash path.
- An isolated import directly from xFormers 0.0.36 and MSLK 1.4.0+cu132 wheels used BF16 [1, 448, 6, 64] and a block-diagonal bias for those two lengths. No forward operator matched. The probe reported missing FA2/FA3, a capability ceiling of 9.0 on its CUTLASS candidate and incompatible bias on split-K. This result is specific to those wheels and workload. Neither wheel entered the baseline environment.
- The optional Triton warning during FLOP counting concerns Triton kernels. The explicit math cross-check independently accounted for the observed discrepancy.

### Frozen reference and selection protocol

The reference at `a0ae97a` supplies 92 run files. The inherited evaluator first calibrates on 512 fitting clips sampled without replacement with NumPy seed 0. The seven training targets correspond, in ascending retained fraction, to RLT thresholds 0.8, 0.6, 0.4, 0.2, 0.1, 0.05 and 0.025. Use that fixed mapping throughout. Disregard the legacy evaluator's nearest-test-token pairing in its optional diagnostic output.

On the original per-clip arrays, [checks/reproduction.py](checks/reproduction.py) gives 95.3476% all-token, 94.2638% RLT at 0.4, and +0.4632 percentage points averaged over seeds and budgets, 95% paired interval [+0.2366, +0.7125]. The stage 0 lead tolerance was set before the local full result to ±0.10 points around +0.46, using the other two gates as a guide. The intervals use 2,000 bootstrap samples of videos with seed 0. All methods, budgets and policy seeds share the same resampled video indices. These intervals condition on fitted weights and do not quantify uncertainty from training entirely new models.

The original calibration and timing folders stay separate. PowerShell command manifests for Stage 0 record the source at launch. [checks/job.py](checks/job.py) archives subsequent Python sources by content hash with command, hardware, wall time and raw one-second NVIDIA telemetry. GPU load includes other desktop work. Training time in the script excludes setup. Process wall time includes it.

### Stage 0 · Frozen-checkpoint reproduction

[Gate and bootstrap results](runs/rtx5070/stage0/gate.json) · [162 matched rows](runs/rtx5070/stage0/reference_points.csv) · [Raw operator timings and metrics](runs/rtx5070/stage0/eval_cuda_repro.json) · [Per-video arrays](runs/rtx5070/stage0/eval_cuda_repro_per_clip.npz)

| Quantity | M5 | RTX 5070 | Difference, points | Outcome |
| --- | ---: | ---: | ---: | --- |
| Full-token top-1 (%) | 95.3476 | 95.2683 | −0.0793 | Pass |
| RLT top-1 at τ = 0.4 (%) | 94.2638 | 94.2109 | −0.0529 | Pass |
| Three-seed lead over RLT (points) | +0.4632 | +0.4884 | +0.0252 | Pass |

The GPU seed-level leads are +0.4569, +0.5136 and +0.4947 points. The pooled paired interval is [+0.2555, +0.7452] points. The inter-platform change in lead has a paired interval of [−0.0340, +0.0844] points. These small differences are consistent with reproduction under the specified tolerances. Full-token correctness changed on three videos and RLT at τ = 0.4 on eight. Decoding and kernel numerics are plausible contributors. The saved correctness arrays alone cannot identify the cause.

Elapsed wall time was 1,361 seconds for the entire sweep including setup, calibration and reporting. These are single-pass measurements. Use the separate repeated timing study for latency claims. The comparison CSV was generated with `python -m checks.export_reference`. Each platform contributes 81 operating points, including spatial and combined heuristics.

Resampling 707 source groups rather than 3,783 individual clips gives a [sensitivity interval](runs/rtx5070/stage0/group_sensitivity.csv) of [+0.191, +0.796] points on the RTX. The mean uses the total clips in each resampled group set as its denominator. The lowest two budgets have the strongest evidence. The group-based result cannot establish a gain across training backbones.

### Timed training and GPU parity

The [training run](runs/rtx5070/stage0/splitv_cuda_test.json) used seed 0, width 128, one feature block, ρ = 0.4, KL at temperature 2, warm-start τ = 0.2, entropy coefficient 0.001, eight workers, eight clips per batch and four rollouts. It completed one warm-start and three PPO epochs in 11.6 script minutes versus [27.9 on the Mac](runs/phase2_ucf101/phase4_splitv_rho0.4_kl.log). The time ratio is 2.41× and the time reduction is 58.4%. These are single training runs. The whole process took 704.05 seconds including setup. Monitors used fitting clips here and a test subset on the Mac. Worker counts differed. These durations are system measurements with multiple differences.

The allocator peaked at 1,128,318,976 bytes allocated and 1,801,453,568 bytes reserved. Across 699 device-wide samples, mean GPU activity was 57.32%, mean power was 122.36 W, maximum temperature was 71 °C and total device memory use reached 3,520 MiB including desktop usage. The output SHA-256 is `99609bd55076703a1e1bbbc5d4aba640100173e6937b39c70bb2fc860ecb313e`.

[Packed inference parity](runs/rtx5070/stage5/parity.json) used six fitting clips, five masks and two precisions. Every retained embedding, run length and coverage matched before the transformer. The maximum absolute logit differences were 1.43 × 10⁻⁶ in FP32 and 0.015625 in BF16. All 60 top predictions agreed. Perturbing one sequence at a time changed its own prediction vector and had exactly zero effect on the other five. The mixed mask spanned 49 to 1,568 tokens. This test establishes local correctness on the sample. Timing and larger-scale prediction agreement are separate checks.

### Development protocol

[Frame audit](records/ucf101-train-lengths.json) and [superseded Stage 1 runs](runs/rtx5070/stage1_header_audit) record a failed first attempt. The initial file audit established that every video decodes but did not compare header lengths with the decoded counts. During per-frame seed 1, worker 6 chose a start beyond the last decoded image of `v_GolfSwing_g22_c03.avi`. Its AVI header declares 348 frames and PyAV returns 275. Across all 9,537 training videos, 153 counts differ, 123 in the fitting groups and 30 in the held-out groups. Only the GolfSwing clip has an overcount large enough to miss the full 61-frame sampling span. The failed log and partial weights are [archived](runs/rtx5070/stage1_header_audit/failed/seed1-header-overcount).

Use actual decoded lengths for randomized UCF101 training samples. Preserve the original deterministic centre view for calibration and scoring. Verification drew 2,000 random windows for the affected clip, covered the 0–274 range and decoded the last possible 16-frame window successfully. Stage 1 was restarted from the public weights, including seed 0. Discard the superseded estimates from selection and keep Stage 0 as the historical-protocol timing reference. Use `python -m checks.frame_counts` on a fresh output path to repeat the audit.

[Integration runs](runs/rtx5070/integration) exercised 32 fitting clips, an eight-video development monitor, 16 calibration clips, gradient accumulation, both policies, all four adaptation masks and the independent KL teacher. The first frozen block and both embedding branches stayed exactly unchanged in all four copies. The next block changed in each case. No test video entered this check. The tiny models validate execution only.

UCF101 groups 23–25 give 1,584 development videos spanning all 101 classes. The other 7,953 videos supply training and calibration. Use a new three-epoch random-mask backbone. Rank A, B and D by mean paired lead over RLT across seven token points and seeds 0, 1, 2. Prefer D on an exact tie. Compare architecture variants at the same seven training-set RLT arithmetic costs, including each selector. Reject a variant unless its mean gain over the base is at least 0.3 points and all three seeds gain. Review achieved calibration residuals before interpreting matched costs.

For adaptation, use one epoch of additional training per copy with the same schedule and budget draws. Freeze both patch branches and all feature blocks read by the selected policy. Shuffle SPLIT-V actions within each clip for the random control, keeping slot zero separate to preserve valid initial coverage. The temporal policy uses the unadapted Stage 1 teacher if KL wins. Require at least 0.3 points of additional lead over equally tuned RLT for every seed before adopting adaptation.

SSv2 has 220,847 nonempty video files. Training and official validation annotations reference 168,913 and 24,777 distinct clips with zero overlap. All referenced files exist. A [single-threaded PyAV audit](records/ssv2-decode.json) decoded the entire archive without reading any class annotations, with 10,008,697 frames across 220,847 videos and 5–142 frames per video. It ran at below-normal CPU priority alongside the first two Stage 3 development seeds. Ten training clips per class, sampled with seed 5070, give 1,740 development clips. From the remaining 167,173, the pilot uses 33,435 clips selected with seed 1234. The public checkpoint may already have seen development clips during its original fine-tuning. The official validation set stays reserved for the final evaluation.

### Stage 1 · Held-out results

The corrected backbone completed 5,964 updates in 6.8 minutes. All-token top-1 was 97.159% on 1,584 development clips. RLT averaged 96.095% over seven thresholds. [The decision record](runs/rtx5070/stage1/decision.json) pools paired predictions by video. Numbers in the last four columns are percentage points relative to RLT.

| Recipe | Mean top-1 (%) | Seed 0 | Seed 1 | Seed 2 | Pooled gap [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 96.065 | −0.361 | +0.253 | +0.018 | −0.030 [−0.32, +0.26] |
| B | 96.399 | +0.244 | +0.505 | +0.162 | +0.304 [+0.02, +0.60] |
| D | 96.453 | +0.487 | +0.090 | +0.496 | +0.358 [+0.07, +0.65] |

Recipe D ranked first by mean, retaining the original KL-based recipe. D exceeded B by 0.054 points [−0.144, +0.250], too small to distinguish reliably. Seed 1 favoured B. The maximum absolute mean training-calibration residual was 0.082 tokens per clip across the nine policies and seven points. Development token usage can diverge from those targets. Per-frame SPLIT averaged 95.629% on its nearest feasible fixed budgets. Its 392-token floor precludes a direct comparison to the smallest target. Stage 2 can reuse the three D checkpoints as the base, re-evaluated at equal total arithmetic budgets.

### Stage 2 · Equal-compute comparison

[Decision and intervals](runs/rtx5070/stage2/decision.json). Each policy used its own fitting-only calibration to seven RLT arithmetic targets, charging the corresponding policy cost. The largest absolute calibration residual was 0.01169 GFLOPs per clip. Report the held-out costs independently. The base had 419,075 parameters and the wider model had 1,360,131. Three extra coarse context blocks add 4.2503 GFLOPs per clip. More PPO rollouts increase fitting cost only.

| Change vs base | Seed 0 | Seed 1 | Seed 2 | Mean gap [95% CI], points |
| --- | ---: | ---: | ---: | ---: |
| Width 256 | −0.415 | +0.216 | −0.343 | −0.180 [−0.370, +0.018] |
| Four feature blocks | −0.595 | +0.081 | +0.045 | −0.156 [−0.364, +0.033] |
| Eight rollouts | −0.225 | +0.532 | +0.153 | +0.153 [−0.006, +0.310] |

No change gained 0.3 points on average or improved every seed. Retain the base. The data do not establish equivalence, especially for additional rollouts. During the subsequent two seeds' six variant jobs, the recorded fraction of steady PPO wall time spent obtaining batches was 0.10–0.16% after the initial worker startup. First warm-start batches took about 23 seconds to arrive. A paired iteration check confirmed that passive timing preserved the same clips, labels and augmented tensors over three epochs in both policy and backbone loops.

### Stage 3 · Adaptation on UCF101 development clips

[Decision record](runs/rtx5070/stage3/decision.json) · [Individual seeds and intervals](runs/rtx5070/stage3/development_summary.csv) · [Adaptation contrasts](runs/rtx5070/figures/dev_adaptation.pdf)

Each of the four backbone copies per seed took 1,988 steps with four clips per step. All used the same starting weights and budget sequence within a seed. Freeze the embedding layers and first block. Refit each learned policy with its own adapted weights, using the initial unadapted teacher for KL. The shuffled arm used randomized SPLIT-V masks for backbone fitting and a newly fitted SPLIT-V policy for inference. Report its change relative to the original SPLIT-V policy.

| Mask used to adapt | Mean top-1 (%) | Mean tokens | Change from each method’s starting point [95% CI], pp |
| --- | ---: | ---: | ---: |
| SPLIT-V | 96.648 | 810.4 | +0.195 [−0.147, +0.541] |
| RLT | 96.326 | 804.0 | +0.231 [−0.096, +0.580] |
| Per-frame | 95.701 | 830.9 | +0.072 [−0.268, +0.403] |
| Shuffled | 96.128 | 813.3 | −0.325 [−0.643, −0.018] |

SPLIT-V led the shuffled control by +0.520 points [+0.216, +0.830]. Its lead over RLT moved from +0.358 to +0.322 points, a change of −0.036 [−0.337, +0.277]. Seed-specific changes were −0.180, −0.063 and +0.135 points. None reached +0.3. Adaptation did not establish an advantage over equal tuning of the comparator. The [frozen recipe](runs/rtx5070/stage3/final/recipe.json) therefore retains D with the original width and no extra adaptation epoch.

### UCF101 · Locked evaluation

[Frozen model list](runs/rtx5070/stage3/final/locked.json) · [Final scores](runs/rtx5070/stage3/final/results.json) · [Per-budget, camera and source-group analysis](runs/rtx5070/stage3/final/details.json)

A shared seed-0 backbone fit on 9,537 training clips took 7.5 minutes, followed by three SPLIT-V fits of 11.4, 11.5 and 11.5 minutes. Three separate per-frame fits used the same backbone. Only training clips entered calibration. One locked pass over all 3,783 test clips took 428.5 seconds including initialization. This duration covers all inference heads, data preparation and output. It is unsuitable for single-method latency estimates.

Full-token accuracy was 95.533%. Averaging the seven training-matched budgets gave SPLIT-V 94.674% at 811.1 tokens versus RLT 94.332% at 833.2 tokens, a lead of +0.342 points [+0.117, +0.577]. Seed leads were +0.223, +0.495 and +0.310. Resampling the 707 source groups gave [+0.058, +0.629]. SPLIT-V led per-frame SPLIT by +0.546 points [+0.294, +0.799] over budgets at or above the per-frame floor. Earlier work used this test set in development. Treat these measurements as a locked comparison within a familiar domain.

Using the original camera estimates, SPLIT-V led RLT by +1.239 points in the low-motion group (1,191 videos) with 27.8% more tokens. In the high-motion group (1,228 videos) it trailed by 0.461 points with 20.8% fewer tokens. The middle group included 1,363 videos and one video lacked valid motion data. The high-minus-low contrast was −1.701 points [−2.268, −1.105]. Different token allocation and class mix confound these descriptive subgroup differences.

### Stage 4 · One-view SSv2 check

The [public 174-class checkpoint](runs/rtx5070/stage4/pretrained.json) gave 85.460% full-token top-1 on 1,740 training examples held out of local fitting. One deterministic centre view per video, 16 frames, 224 × 224 pixels and six heads. The checkpoint was originally fine-tuned on this dataset. Use official validation for generalization.

### Stage 4 · Pilot on 20% of eligible SSv2 clips

[Single-seed development results](runs/rtx5070/stage4/pilot/results.json). Using 33,435 fitting clips, seed 0, the locked recipe and 1,740 development clips, the full-token score after random-mask training was 81.839%. The warm-started pretrained model had scored 85.460% with all tokens before local training. The four-budget SPLIT-V lead over RLT was +3.966 points [+3.161, +4.814]. It led per-frame SPLIT by +0.718 [+0.014, +1.452] and no-reuse by +0.302 [−0.345, +0.963]. Intervals condition on a single realization. Official validation remained sealed.

| Training target retained | RLT (%) | Per-frame (%) | SPLIT-V (%) | No-reuse (%) | SPLIT-V minus RLT, pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25% | 66.782 | 75.402 | 77.184 | 75.402 | +10.402 |
| 40% | 75.920 | 78.851 | 79.483 | 79.368 | +3.563 |
| 60% | 79.483 | 80.690 | 80.690 | 80.862 | +1.207 |
| 80% | 80.632 | 80.862 | 81.322 | 81.839 | +0.690 |

The four successful fits took 23.94, 20.13, 37.93 and 44.14 minutes of process wall time for backbone, per-frame, SPLIT-V and no-reuse respectively. The first no-reuse fit [stopped during a planned Windows upgrade](runs/rtx5070/stage4/pilot/failed/windows-reboot-0640/interrupt.json). The final logged step was 3,100 of 4,179 in the third PPO epoch. The complete repeat began from initialization. All 133 overlapping training log entries agreed at printed precision after removing elapsed time. The other three completed jobs were verified and reused.

### Full SSv2 scheduling observation

In epoch 0 of the first full backbone run, median local rates from the 100-step training log were 57.75 clips/s at steps 200–1,100, 75.25 at 1,300–1,800, 58.10 at 2,000–2,300 and 74.75 at 2,500–2,800. The training process alternated between all 32 logical processors and the 16 on performance cores. Workers retained all 32. The repeated increase motivated keeping the latter setting on the training process. These consecutive windows cover different clips and masks, so they are an operational check only. See [host setup](SETUP.md#full-ssv2-host-scheduling).

A second [Windows service-pack restart](runs/rtx5070/stage4/full/failed/windows-reboot-0649/interrupt.json) on 28 December stopped the full seed-2 SPLIT-V policy at warm-start step 600 of 20,896. The interrupted process had no saved weights. All ten previously completed model hashes matched. Only the affected policy repeated with identical arguments. The first three printed warm-start losses reproduced at 0.226, 0.233 and 0.196. Device and driver remained unchanged. Interruptions and downtime are excluded from successful fit times.

### Stage 4 · Full training and the same development clips

The [three full fits](runs/rtx5070/stage4/full_dev/results.json) used 167,173 eligible training examples apiece. The 12 successful training processes took 29.03 hours in total, including process startup. The following rows show wall minutes for each fit. Calibration, evaluation, motion analysis and interrupted work are excluded.

| Fit | Seed 0 | Seed 1 | Seed 2 |
| --- | ---: | ---: | ---: |
| Backbone | 119.39 | 120.65 | 117.13 |
| Per-frame SPLIT | 90.97 | 90.38 | 90.36 |
| SPLIT-V | 188.58 | 184.71 | 183.82 |
| No REUSE | 187.10 | 184.09 | 184.48 |

Both development comparisons used the same 1,740 held-out clips. At seed 0, moving from the pilot to the full fits increased SPLIT-V by +1.509 points [+0.445, +2.629] and RLT by +1.034 [+0.014, +2.026]. Update counts and the calibration pool also changed. Across all full seeds on these clips the uncompressed model reached 82.605%, RLT 76.547%, per-frame SPLIT 80.330%, no REUSE 80.469% and SPLIT-V 80.848%. The four-budget SPLIT-V lead was +4.301 points [+3.635, +5.014]. Development and official validation shared [locked models and calibration settings](runs/rtx5070/stage4/full/locked.json). These development numbers are separate from the official validation results.

### Stage 4 · Official SSv2 validation

[Frozen analysis inputs](runs/rtx5070/stage4/full/analysis_lock.json) · [Joint settings](runs/rtx5070/stage4/full/joint.json) · [Paired intervals](runs/rtx5070/stage4/full/results.json) · [Three-dataset comparison](runs/rtx5070/stage4/transfer_points.csv)

One joint evaluation of 24,777 distinct validation videos used the 15 locked method and seed combinations, giving 51 settings. It took 3,053.58 seconds including initialization, decoding and recording. Device activity averaged 86.46% and power averaged 190.37 W. Peak sampled device memory was 2,878 MiB, with PyTorch peaks of 1,054 MiB allocated and 1,630 MiB reserved. The separate motion analysis took 1,202.43 seconds. No model or price changed after reviewing the development scores.

Full-token top-1 was 63.591% [63.049, 64.151] with individual scores of 63.603%, 63.506% and 63.664%. The 19.014-point difference from full-model development accuracy highlights the importance of official validation. The original pretrained checkpoint may have seen the development clips. The drops cannot be attributed to a single cause from this comparison.

| Training retention target | RLT (%) | Per-frame (%) | SPLIT-V (%) | No REUSE (%) | SPLIT-V / RLT tokens | Gap to RLT, pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 25% | 49.067 | 59.586 | 59.984 | 59.589 | 392.5 / 370.5 | +10.917 [+10.491, +11.367] |
| 40% | 57.630 | 61.785 | 62.031 | 61.966 | 629.6 / 586.4 | +4.401 [+4.070, +4.744] |
| 60% | 61.349 | 62.796 | 62.908 | 62.876 | 933.3 / 880.9 | +1.559 [+1.324, +1.801] |
| 80% | 62.940 | 63.305 | 63.412 | 63.266 | 1,244.3 / 1,204.0 | +0.472 [+0.315, +0.631] |
| Mean | 57.746 | 61.868 | 62.084 | 61.924 | 799.9 / 760.4 | +4.337 [+4.130, +4.556] |

The primary gate passed. SPLIT-V led RLT by +4.482, +4.253 and +4.277 points for seeds 0–2. The pooled relative gain was 7.51%. The paired interval uses 2,000 video resamples with seed 0, conditional on the fitted models. SPLIT-V retained 5.19% more tokens than RLT after transfer despite matching the training targets. Its mean reduction from 1,568 was 48.98% versus 51.50% for RLT. The comparison leaves the gap at precisely equal validation tokens unresolved. No post-hoc validation calibration was performed.

SPLIT-V led per-frame SPLIT by +0.216 points [+0.113, +0.314] with 0.75% fewer tokens. Against the separately trained no-REUSE model, the difference was +0.160 [+0.081, +0.244] with 0.55% fewer tokens. All three paired seed differences were positive in both comparisons. Most of the gap over RLT remained when reuse was disabled.

The [motion table](runs/rtx5070/stage4/transfer_camera.csv) uses thresholds of 2.180 and 5.299 pixels per sampled frame step from 1,000 training videos. Of 371,655 validation frame pairs, 2,017 failed the affine fit criterion. All videos retained a valid displacement estimate. The SPLIT-V lead over RLT was +6.544 points on 9,642 low-motion clips (+35.69% tokens), +3.666 on 7,683 middle clips (+1.42%) and +2.174 on 7,452 high-motion clips (−16.39%). The high-minus-low contrast was −4.370 points [−4.908, −3.889]. The motion proxy, class mix and unequal subgroup allocation preclude a causal attribution.

### HMDB51 · Intake and camera protocol

The [intake manifest](records/hmdb51.json) records the source revision and checksums. The 51 action folders cover all 6,766 listed filenames. PyAV decoded 632,635 frames with 18–1,062 frames per video. Each official split gave 3,570 training clips and 1,530 test clips. Calibration uses a seeded subset of 512 fitting clips within each split with zero intersection with its test set. Real training and centre-view batches passed for all three splits. Video identity is the full filename stem. The three test lists include 4,243 unique videos. Keep repeated videos together during bootstrap resampling. Use the original static and moving camera annotations as defined in [SETUP.md](SETUP.md), with separate counts and achieved token budgets for each group.

### HMDB51 · Locked results

[Three-split results](runs/rtx5070/hmdb51/results.json) · [Training-only calibration lock](runs/rtx5070/hmdb51/analysis_lock.json)

Nine independently fine-tuned backbones and 27 policy fits completed. Each official split had one joint evaluation after all nine runs and their calibrations were locked. There were 4,590 test entries from 4,243 videos, with 309 identities occurring more than once. The intervals below resample video identities as clusters and give equal weight to the three official splits.

The full model averaged 76.507% top-1. Over seven thresholds SPLIT-V averaged 74.489% at 892.3 tokens versus 72.981% at 890.8 for RLT. The +1.508-point lead [+1.199, +1.816] amounts to a 2.07% relative improvement. At τ = 0.8 the lead reached 5.664 points. At τ = 0.025 RLT led by 0.240. The largest SPLIT-V calibration miss was 0.5625 tokens. The per-frame and no-reuse policies have a 392-token floor. Comparing only the six feasible budgets gives SPLIT-V +0.399 points [+0.152, +0.642] over per-frame and +0.139 [−0.087, +0.362] over no-reuse. The independent contribution of reuse remains unresolved in this comparison.

| SPLIT-V minus RLT, points | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Split 1 | +0.952 | +1.447 | +1.429 | +1.276 |
| Split 2 | +1.410 | +0.952 | +1.709 | +1.357 |
| Split 3 | +1.485 | +1.354 | +2.838 | +1.892 |

On 1,783 static entries, the lead was +2.490 points [+1.899, +3.040] with 12.11% more tokens. On 2,807 moving entries, the lead was +0.884 [+0.517, +1.247] with 5.80% fewer tokens. The moving-minus-static contrast was −1.607 points [−2.281, −0.907]. This repeated attenuation in the moving group coexists with a positive mean advantage on HMDB51. Motion labels, activity mix and spending differ across groups and datasets.

### Input preparation

[Single-worker probe](records/clip-lengths.json) from `python -m checks.clip_lengths` on 512 fitting videos per corpus, eight warm-up items, subset seed 1234 and augmentation seed 5070. Durations are container durations. Source frame counts came from a separate full decode. The timed section includes opening the file, decoding and preparing the actual augmented 16-frame tensors. The regular training queue was active, so CPU contention, caching, worker start-up and overlapping GPU work preclude converting these values directly into epoch times.

| Fitting set | Mean seconds | Mean source frames | Preparation mean / p90 (ms per clip) |
| --- | ---: | ---: | ---: |
| UCF101 dev protocol | 7.29 | 189.1 | 13.2 / 19.1 |
| SSv2 full | 3.72 | 43.8 | 21.6 / 29.3 |
| HMDB51 split 1 | 3.20 | 94.9 | 16.2 / 22.4 |

SSv2 took 64% longer to prepare than UCF101 despite shorter source videos. Its WebM loader decodes to the end and resizes sampled frames. The AVI readers can stop at the last requested frame. Absolute source duration does not determine transformer input length. The model always receives 16 frames with a 224 × 224 crop.

### Stage 5 · Model-only inference

[516 trials](runs/rtx5070/stage5/trials.jsonl) · [Median and range](runs/rtx5070/stage5/timing_summary.csv) · [Attention profiles](runs/rtx5070/stage5/timing_components.csv) · [Time comparisons](runs/rtx5070/stage5/time_pairs.csv)

The desktop was at 1–2% GPU activity over ten pre-run samples. No training ran concurrently. Windows display applications stayed open. Each combination received two warm-up batches per trial and three trials with randomized method order. The 512 centre-view examples are the original reference subset. After warm-up, 510, 496 and 448 clips remained at batch sizes 1, 8 and 32. Data loading, normalization and transfers precede the first timed synchronization. Embedding, selection, assembly and backbone computation through argmax count toward total time. Medians below are milliseconds per clip at batch 8. The original reference uses one trial. SPLIT-V in this table uses the M5 seed-0 training calibration. Median components need not sum to median total.

| Method | M5 | RTX padded | RTX packed | Packed selection | Packed gain vs padded |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 14.489 | 4.487 | 4.471 | 0.022 | 1.004× |
| RLT 0.4 | 9.836 | 3.040 | 2.274 | 0.061 | 1.337× |
| SPLIT-V at 0.4 | 9.300 | 3.692 | 3.245 | 1.127 | 1.138× |
| RLT 0.8 | 6.612 | 2.234 | 1.854 | 0.061 | 1.205× |
| SPLIT-V at 0.8 | 6.895 | 3.193 | 2.688 | 0.940 | 1.188× |

Packing helped RLT particularly at 0.4, where 598 retained tokens had occupied 984 padded positions. Profiler measurements of the 12 attention kernels fell from 0.695 to 0.313 ms per clip. With the same comparator, SPLIT-V fell from 0.410 to 0.271 ms. Removing padded rows also affects the transformer projections and MLP. The learned selector alone cost 1.127 ms in the packed 0.4 comparison versus 0.061 ms for RLT. Variations in independently timed selector work cannot be credited to the packing kernel.

The independent three-seed timing analysis uses locally calibrated points. A descriptive window of at most 1.05× between median times gives five matches among 98 cross-budget pairs. Two intervals favour RLT, three include zero and none favour SPLIT-V. For example, packed SPLIT-V at 0.4 took 3.213 ms against 3.129 ms for packed RLT at 0.1 and trailed by 1.075 points [−1.949, −0.269] on the same 496 clips. These exploratory intervals condition on the timed sample, selected candidates and fitted models. They omit timing uncertainty and multiplicity corrections.

[Layout agreement](runs/rtx5070/stage5/layout_agreement.csv) showed identical counts for every paired trial. One batch-8 seed-0 SPLIT-V setting at τ = 0.6 lost one correct prediction out of 496 in each of three trials. All other comparisons preserved the class decision. The pre-timing parity sample alone would have missed this discrepancy.

### Matched clip sensitivity

[ID ledger](runs/rtx5070/stage5/timing_ids.csv) · [Per-repeat subset measurements](runs/rtx5070/stage5/common_clip_trials.csv) · [Aligned medians and ranges](runs/rtx5070/stage5/common_clip_summary.csv)

The main timing file stores one JSON object per method, layout, batch size and repeat, with 516 lines in total. The launch metadata is a separate JSON. The same ordered 512 IDs were loaded for each batch size. Removing two warm-up batches leaves list positions 3–512, 17–512 and 65–512 respectively. The final 448 IDs make up whole batches at all three sizes. A secondary analysis sums only those saved batch times across the 48 method/layout combinations common to all sizes, with three repeats each. Every RLT token vector agrees with the corresponding original per-clip records. Across the 48 combinations, the median absolute change in median latency was 0.129% at batch 1 and 0.237% at batch 8. The maximum was 1.629% at batch 8. Batch 32 already used exactly those IDs. Keep full-trial allocator peaks separate because they cannot be recalculated for a subset.
