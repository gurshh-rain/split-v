# SPLIT-V

For the local RTX 5070 reproduction, start with [Windows setup and checks](SETUP.md).
The [experiment log](EXPERIMENTS.md) separates these measurements from the original results below.
See the [research notes](RESEARCH.md), [roadmap](ROADMAP.md) and [local changes](CHANGELOG.md).
The [three-dataset CUDA policy study](EXPERIMENTS.md#five-policy-optimizations-on-the-rtx-5070) compares four candidate implementations with accelerated RLT and two earlier controls.

| RTX 5070 study | Report | Measurements |
|---|---|---|
| Reproduction, training and packed attention | [Initial report](reports/SPLIT_V_RTX5070_Results.pdf) | [Evaluation points](reports/results/joint_points.csv) |
| Parallel memoryless selection | [Method and ablation](reports/parallel_memoryless/report.md) | [Parity](reports/parallel_memoryless/accuracy_parity.csv) |
| Coarse projection and cosine | [CUDA features](reports/optimized_features/report.md) | [Direct comparisons](reports/optimized_features/outer_comparisons.csv) |
| Three-dataset distillation | [Student policies](reports/lean_study/report.md) | [Comparisons](reports/lean_study/comparison.csv) |
| Selective projection and fixed counts | [Policy optimizations](reports/rapid_study/SPLIT_V_Policy_Optimization_5070.pdf) | [Full analysis](reports/rapid_study/report.md) |

SPLIT-V trains a small reinforcement learning policy to decide, for each region of each video frame,
whether to reuse the previous frame's token, keep a coarse patch, or split it into fine patches. The aim
is to make video transformers much cheaper without losing accuracy, especially when the camera is moving.
The full plan is in `SPLIT-V_Research_Proposal.pdf`.

## Phase 1: image warm-up (small SPLIT reproduction)

Goal from the proposal: reproduce a small SPLIT (DeiT-S from timm, Imagenette, 2-level quadtree, PPO
policy) and compare against uniform, random and entropy splits.
**Checkpoint: the learned policy beats random and entropy at equal tokens.**

### Setup

```bash
conda create -n splitv python=3.12 && conda activate splitv
pip install -r requirements.txt
```

The first run for a dataset (`--dataset imagewoof` or `imagenette`) downloads it from fast.ai (about 330 MB) into
`data/raw/` and caches decoded images as uint8 arrays in `data/cache/<dataset>/` (about 2.2 GB). Only Imagewoof is
kept locally, and Imagenette is re-downloaded on demand. Runs on CUDA, Apple MPS or CPU (`--device`).

### Run

```bash
python -m splitv.train_backbone --epochs 5 --amp          # Stage A: adapt DeiT-S to mixed tokens
python -m splitv.train_policy --rho 0.6 --amp              # Stage B: warm-start + PPO, backbone frozen
python -m splitv.evaluate --policy runs/phase1/policy_rho0.6.pt --amp
```

Add `--limit 256` to any command for a quick smoke test.

### What is implemented

| Piece | File | Follows |
| --- | --- | --- |
| 2-level quadtree: 7x7 coarse 32 px regions, each splits into 4 x 16 px (49 to 196 tokens) | `splitv/mixed_vit.py` | SPLIT, classification setting |
| Coarse embedding `E(resize(P)) + ZeroMLP(Conv(children))`, centre-averaged position embeddings | `splitv/mixed_vit.py` | APT |
| Variable-length batches: tokens packed to the front, padding masked in attention | `splitv/mixed_vit.py` | APT / RLT packing (padded form, since MPS has no varlen attention) |
| Stage A: fine-tune on random splits, k ~ U{0..49}, so no selection rule is favoured | `splitv/train_backbone.py` | proposal 3.4 Stage A |
| Policy: parent-to-children cross-attention + 2-layer MLP, optional context layers | `splitv/policy.py` | SPLIT decision network |
| Warm-start on cosine-dissimilarity pseudo-labels (BCE) | `splitv/train_policy.py` | SPLIT |
| PPO: one-step episodes, K = 4 rollouts, leave-one-out advantage, cost `(CE + lam*P)/(1+lam)`, dual ascent on lam for the budget rho | `splitv/train_policy.py` | SPLIT |
| Baselines: random, entropy (APT criterion), cosine dissimilarity; uniform coarse/fine are the k = 0 / 49 endpoints | `splitv/heuristics.py` | proposal Phase 1 |
| Equal-token evaluation: every method splits exactly its top-k regions | `splitv/evaluate.py` | proposal Phase 1 checkpoint |

Correctness checks: with every region split, the model matches stock timm DeiT-S to 2e-6.
A padded batch with mixed split counts matches unpadded single-image forwards to 7e-6.

### Deviations from SPLIT (deliberate, for a laptop-scale warm-up)

- The backbone is not fine-tuned during warm-start, because Stage A already adapted it to mixed tokens.
- The PPO ratio is clipped per region with a shared advantage rather than on the joint 49-way mask,
  which is more stable for a factorised policy.
- With far fewer updates than ImageNet, the learning rates are higher: policy 1e-4 (SPLIT uses 1e-5) and dual 1e-2 (SPLIT uses 5e-4).
- bf16 autocast on all devices.
- Anti-collapse settings (added after the first run collapsed to all-coarse): initial lam 0.1 and dual
  learning rate 0.1, so lam adapts within tens of steps, plus an exploration floor so that every
  training split probability stays in [0.05, 0.95]. The collapsed run's logs are kept in `runs/phase1/collapsed_v1/`.

### Results (2026-11-29, Apple M5, bf16; each full pipeline takes about 15 min)

Every method splits exactly its top-k regions, so each row compares methods at an identical token count.
Random is averaged over 3 seeds. Throughput is measured for DeiT-S inference at batch 64 on MPS.

**Imagewoof** (10 dog breeds, 3,929 val images), in `runs/phase1_imagewoof/`:

| k splits | tokens | img/s | random | entropy | cosine | policy (rho 0.6) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 49 | 2015 | 91.12 | 91.12 | 91.12 | 91.12 |
| 6 | 67 | 1668 | 92.84 | 93.87 | 93.66 | **93.97** |
| 12 | 85 | 1421 | 94.16 | **95.19** | 94.73 | 95.11 |
| 18 | 103 | 1232 | 95.20 | 95.83 | 95.32 | **95.95** |
| 23 | 118 | 1111 | 95.51 | 95.98 | 95.90 | **96.11** |
| 30 | 139 | 970 | 95.95 | 96.23 | 96.31 | **96.49** |
| 36 | 157 | 878 | 96.21 | 96.18 | 96.23 | **96.56** |
| 42 | 175 | 806 | 96.29 | 96.46 | 96.46 | **96.54** |
| 49 | 196 | 716 | 96.51 | 96.51 | 96.51 | 96.51 |

- Policy vs random: ahead at every budget, by 0.65 points on average (up to 1.1). **Pass.**
- Policy vs entropy: ahead at 6 of 7 budgets, by 0.14 points on average. That is about 5 images,
  inside the noise for 3.9k images. **Not demonstrated.**
- At 118 tokens (rho 0.6) the model runs 1.55x faster than the full 196-token ViT for a 0.4-point drop.
  The policy plus embedding alone runs at about 5,400 img/s.
- PPO adds about 0.2 points at the trained budget over the cosine warm-start.

**Imagenette** (3,925 val images), in `runs/phase1/`: too easy to separate the methods. All-coarse already
scores 95.7% and all-fine 99.4%, and every method lies within 0.1 to 0.4 points (4 to 16 images) of the others.

**Figures:** `python -m splitv.visualize` writes `runs/phase1_imagewoof/figures/pipeline_k10.png` (one image through
the pipeline) and `comparison_k10.png` (4 random val images, each method at 79 tokens). Use `--policy`/`--k` for other budgets.

### Improvements (2026-11-30), Imagewoof

1. **Coarse-pass features (`--feat-blocks L`).** The policy sees the 49 coarse tokens after the first L frozen
   ViT blocks instead of raw patch embeddings, so it knows *what* is in a region.
2. **Stage C (`train_backbone --init ... --masks policy|entropy --freeze-first 4`).** The backbone is tuned on each
   method's own masks, and every method gets the same recipe.
3. **Paired bootstrap CIs** in `evaluate.py`, plus exact per-pipeline FLOPs (selection cost included).

Mean gap over k = 6..42 at **equal tokens**, as a paired 95% CI in points:

| policy (rho 0.4) | selection cost | vs random | vs entropy |
| --- | --- | --- | --- |
| original (raw embeddings) | 0.9% of ViT | +0.56 [+0.29, +0.83] | +0.05 [-0.17, +0.26] tie |
| 1 coarse-pass block | 2.8% | +0.72 [+0.46, +0.97] | +0.21 [-0.00, +0.44] tie |
| 2 blocks | 4.7% | +0.62 [+0.35, +0.89] | +0.11 [-0.09, +0.32] tie |
| **4 blocks** | 8.6% | +0.79 [+0.53, +1.06] | **+0.28 [+0.09, +0.49] better** |
| **4 blocks + Stage C** (vs entropy + its own Stage C) | 8.6% | +0.88 [+0.63, +1.13] | **+0.33 [+0.12, +0.53] better** |

At **equal compute** (GFLOPs per image including selection, `flops_vs_accuracy.json`), the picture differs:

- No variant dominates overall.
- Entropy is best at 43-54% of full compute.
- The 1-block policy is best from about 60% upward. At about 75% of full compute it reaches full-model accuracy
  (96.53 against 96.51), while entropy is still at 96.21.
- The 4-block policy's per-token gain is used up by its 8.6% selection cost.

Wall-clock timing on the Mac was unreliable during these runs because other apps were competing for the GPU.
The FLOP counts are exact. Re-time on an idle machine or a CUDA GPU.

### Phase 1 verdict

With coarse-pass features, the learned policy beats both random and entropy at equal tokens, with 95% CIs that
exclude zero. **The Phase 1 checkpoint is met.** The caveat for the paper: per unit of *compute*, the gain over entropy
is small (at most about 0.3 points) and only appears above about 60% of full compute, with a 1-block coarse pass.
This is consistent with SPLIT's own finding that on classification learned and entropy splits are close. The stronger case
for learning should come from video (REUSE, camera motion). For Phase 2+, the recommended default is
`--feat-blocks 1`, which on video becomes a cheap coarse pass the GRU policy runs on every frame.

## Phase 2: video setup (VideoMAE ViT-S, UCF101, uniform / random / RLT baselines)

Goal from the proposal: load a pretrained VideoMAE ViT-S, build the UCF101 loader, implement uniform, random and RLT
baselines and token-budget logging. **Checkpoint: baselines reproduce reasonable accuracy; throughput measured.**

### Setup

```bash
pip install -r requirements.txt     # adds transformers (VideoMAE weights) and av (PyAV decoding)
```

The first run downloads UCF101 (6.9 GB RAR + split lists) into `data/raw/ucf101/` and extracts it with `bsdtar`
(built into macOS). Clips are decoded on the fly (about 7 ms each), so there is no frame cache.

### Run

```bash
python -m splitv.video_vit                                              # self-check against Hugging Face VideoMAE
python -m splitv.train_video --out runs/phase2_ucf101 --epochs 3 --amp  # Stage A (add --resume after a stop)
python -m splitv.eval_video  --out runs/phase2_ucf101 --amp             # every baseline, token logging, speed
```

On a 16 GB Mac that is also running other apps, export `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.25`
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45` and pass `--workers 1`. Otherwise training can push the machine into swap and
slow down tenfold (see `architecture.md` §11.6).

### What is implemented

| Piece | File | Follows |
| --- | --- | --- |
| VideoMAE ViT-S (K400 fine-tuned) re-implemented; matches Hugging Face's output to 7e-7 | `splitv/video_vit.py` | VideoMAE |
| 16 frames × 224², 2 × 16² tubelets: 8 slots × 196 = 1568 tokens; 2 × 32² coarse regions: 8 × 49 = 392 | `splitv/video_vit.py` | proposal 3.1 |
| Each (slot, region) is COARSE, SPLIT (each fine token can still be dropped) or DROP, all held in one `valid` mask | `splitv/video_tokens.py` | proposal 3.1 |
| Coarse embedding: APT's resize + ZeroMLP, per slot | `splitv/video_vit.py` | APT, Phase 1 |
| Dropped tokens: run lengths + learnable length embedding | `splitv/video_vit.py` | RLT |
| Coverage-weighted mean pooling: each token is weighted by the number of (slot, cell) pairs it stands for | `splitv/video_vit.py` | new (`--pool mean` is RLT's) |
| RLT's static-tubelet test, as in the official code | `splitv/video_tokens.py` | RLT |
| Stage A: random spatial / mixed / temporal tokenizations, equal token counts within a batch | `splitv/train_video.py` | proposal 3.4 |
| Token-budget logging (mean ± std, min, max, action fractions), exact GFLOPs, clips/s, paired bootstrap | `splitv/eval_video.py` | proposal §5 |

Correctness checks (`python -m splitv.video_vit`): with every region split, the model matches Hugging Face's VideoMAE
to 7e-7, and a padded mixed batch matches single-clip forwards to 2e-7. The analytic FLOP count equals
`FlopCounterMode` at 392 and 1568 tokens (22.4 and 114.8 GFLOPs).

**Note: the Hugging Face config for `MCG-NJU/videomae-small-finetuned-kinetics` says 16 attention heads, but the weights
were trained with 6.** Loaded as-is, the stock model labels its own demo clip "making pizza" (0.17); with 6 heads it
says "eating spaghetti" (0.88). `MixedVideoViT` forces 6 heads for 384-dim models.

### Choices that differ from RLT

- **Shared backbone.** RLT fine-tunes on its own masks. Here every method is scored on one Stage A backbone trained on
  random masks, as in Phase 1, so no selection rule is favoured. Stage C (`train_video --init backbone.pt --masks rlt`)
  is available for tuning a backbone per method.
- **Pooling.** Coverage-weighted mean, so a token that stands for 4 slots counts 4 times, and the pooled feature of an
  all-fine clip is unchanged. RLT uses a plain mean over kept tokens.
- **Length embedding initialisation.** Zero, so the pretrained model is exactly reproduced at the start. RLT uses
  truncated normal (0.02).
- **Evaluation view.** One centre clip × one crop (16 frames, stride 4), not multi-view.

### Results (2026-12-22, Apple M5, bf16), in `runs/phase2_ucf101/`

**Stage A.** The run started from the K400 fine-tuned checkpoint with a new 101-way head and trained for 3 epochs on
split-1 train (9,537 clips): 7,152 steps at batch 4 with activation checkpointing, 88 min. At step 1,300, other apps
pushed the machine into swap and training fell to 0.4 clips/s. It was stopped and resumed from the step-1,000
checkpoint, and the rest of epoch 0 used a fresh shuffle (logs: `stageA_part1.log`, `stageA.log`).

**Test set: all 3,783 split-1 test clips** (`eval_baselines.json`, `.png`, per-clip `.npz`).

Spatial baselines at equal tokens (each top-k row splits exactly k regions in every slot):

| k / slot | tokens | GFLOPs | random split | entropy split |
| --- | --- | --- | --- | --- |
| 0 (all coarse) | 392 | 22.4 | 90.91 | 90.91 |
| 6 | 536 | 30.9 | 93.02 | 93.34 |
| 12 | 680 | 40.3 | 93.66 | 94.71 |
| 18 | 824 | 50.4 | 94.48 | 94.71 |
| 24 | 968 | 61.3 | 94.42 | 94.98 |
| 30 | 1112 | 72.9 | 95.32 | 95.35 |
| 36 | 1256 | 85.3 | 95.43 | 95.16 |
| 42 | 1400 | 98.5 | 95.19 | 95.16 |
| 49 (all fine) | 1568 | 114.8 | 95.35 | 95.35 |

RLT against random dropping of the same number of fine tokens in each clip (paired 95% CI in points):

| τ | tokens mean ± std (min-max) | kept | GFLOPs | RLT | matched random drop | RLT − random |
| --- | --- | --- | --- | --- | --- | --- |
| 0.025 | 1326 ± 257 (280-1568) | 85% | 92.8 | 95.19 | 95.08 | +0.11 [-0.13, +0.37] tie |
| 0.05 | 1190 ± 322 (245-1568) | 76% | 81.4 | 95.40 | 94.85 | **+0.56 [+0.19, +0.95]** |
| 0.1 | 1029 ± 353 (215-1568) | 66% | 68.4 | 95.45 | 94.66 | **+0.79 [+0.37, +1.24]** |
| 0.2 | 838 ± 340 (197-1568) | 53% | 53.5 | 95.00 | 94.00 | **+1.00 [+0.50, +1.51]** |
| 0.4 | 610 ± 285 (196-1540) | 39% | 37.2 | 94.26 | 93.44 | **+0.82 [+0.29, +1.32]** |

At equal compute, interpolating the spatial curves at each RLT point's GFLOPs:

| τ | GFLOPs (% of full) | RLT | random split | entropy split |
| --- | --- | --- | --- | --- |
| 0.4 | 37.2 (32%) | 94.26 | 93.44 | 94.25 |
| 0.2 | 53.5 (47%) | 95.00 | 94.46 | 94.79 |
| 0.1 | 68.4 (60%) | 95.45 | 94.97 | 95.20 |
| 0.05 | 81.4 (71%) | 95.40 | 95.39 | 95.22 |

What the numbers show:

- **Accuracy is reasonable.** All-fine reaches 95.35% top-1 with one view. All-coarse (392 tokens, 20% of the FLOPs)
  still reaches 90.91%.
- **RLT reproduces.** At τ = 0.1 it matches full accuracy (95.45 against 95.35) with 34% fewer tokens and 40% fewer
  FLOPs. From τ = 0.05 to 0.4 it beats random dropping of the same tokens by 0.6 to 1.0 points, with CIs that exclude 0.
- **Entropy splitting vs random:** +0.27 [-0.01, +0.56] averaged over k, a tie. It is clearly ahead only at k = 12.
- **RLT vs the spatial baselines at equal compute:** RLT is level with entropy splitting at 32% of full compute and
  ahead by at most 0.25 points from 47% to 60%. Temporal dropping and spatial coarsening are about equally good on
  UCF101, which is why a combined baseline (entropy split + RLT drop) is needed before claiming SPLIT-V's gains come
  from learning.
- **RLT's budget is per clip, not fixed.** At τ = 0.1 a clip keeps 215 to 1568 tokens. Static classes keep about a
  third (PlayingPiano, WritingOnBoard 32%; Typing 40%), while moving classes keep almost everything (Punch 91%,
  Swing 95%). In the most static quarter of clips (14-47% kept), RLT loses 0.4 points against full while random
  dropping loses 2.0.

**Throughput** (batch 16, MPS):

| tokens per clip (fixed, no padding) | 392 | 536 | 680 | 968 | 1256 | 1568 |
| --- | --- | --- | --- | --- | --- | --- |
| clips/s, other apps running (Phase 2 run) | 153 | 110 | 97 | 69 | 53 | 40 |
| clips/s, machine otherwise idle (Phase 3 run) | 235 | 188 | 159 | 116 | 90 | 71 |

At a fixed token count, speed follows tokens: all-coarse (5.1× fewer FLOPs) runs 3.3-3.8× faster than all-fine. As run, though, RLT at τ = 0.1
gives only 44 clips/s against 36 for all-fine, a 1.2× speedup for 40% fewer FLOPs. A padded batch costs as much as its
longest clip, and RLT's token count varies too much from clip to clip. RLT's own code avoids this with block-diagonal
(xformers) attention on CUDA, which MPS lacks. A variable SPLIT-V budget has the same problem, so wall-clock claims need
packed attention or batches grouped by token count on CUDA.

### Phase 2 verdict

The baselines reach reasonable accuracy and reproduce RLT's main result (full accuracy at about 60% of the FLOPs,
better than dropping at random), and FLOPs and throughput are measured. **The Phase 2 checkpoint is met.**
Two findings shape the next phases:

1. On UCF101, little accuracy is left to gain above about 50% compute: RLT is 0.35 points below full at 47% and level
   with it at 60%. SPLIT-V has to win at lower budgets.
2. Its speedups need packed attention to show up in wall-clock time.

## Phase 3: per-frame SPLIT (no temporal memory)

Goal from the proposal: apply the image policy frame by frame with no memory, as the "no temporal" baseline.
**Checkpoint: an accuracy vs tokens curve for per-frame SPLIT.**

Phase 1's checkpoint cannot be reused as-is, because it reads the features of a different backbone (DeiT-S on
Imagewoof). So Phase 1's policy network and recipe are re-trained on the Stage A video backbone and applied to each
slot (one 2-frame tubelet) as if it were an image:

- The policy for slot s sees only that slot's 49 coarse tokens, after 1 frozen ViT block run on that slot alone (Phase 1's
  recommended `--feat-blocks 1`).
- It never sees another slot, so it cannot reuse or drop tokens or react to change. It only chooses COARSE or SPLIT per region.
- Selection costs 2.0 GFLOPs per clip, 1.8% of a full forward pass, and that cost is included in every policy GFLOPs figure.

### Run

```bash
python -m splitv.train_video_policy --rho 0.4 --feat-blocks 1 --amp       # warm-start + PPO, about 26 min
python -m splitv.train_video_policy --rho 0.4 --feat-blocks 1 --amp \
    --rl-epochs 0 --name vpolicy_ws_rho0.4_f1.pt                          # warm-start only, about 2 min
caffeinate -i python -m splitv.eval_video --amp --workers 1 --bs 8 --reuse baselines --tag phase3 \
    --policy runs/phase2_ucf101/vpolicy_rho0.4_f1.pt runs/phase2_ucf101/vpolicy_ws_rho0.4_f1.pt
```

`--reuse baselines` loads the Phase 2 settings (uniform, random, entropy, RLT) from `eval_baselines.json` and its
per-clip `.npz` instead of re-running them. It re-runs `uniform_fine` to check that the clips line up, then computes
only the new settings. `caffeinate -i` keeps the Mac from idle-sleeping during the run. Without it, an unattended run slowed to about 10 clips per
minute (`architecture.md` §11.6).

### What is implemented

| Piece | File |
| --- | --- |
| Per-slot coarse pass (first L blocks over each slot's 49 coarse tokens, nothing crosses slots) | `MixedVideoViT.coarse_context` |
| Phase 1's `SplitPolicy` applied per slot, giving logits (B, 8, 49) | `train_video_policy.video_policy_logits` |
| Warm-start: BCE on per-slot top-k cosine dissimilarity between coarse and fine embeddings | `train_video_policy.py` |
| PPO as in Phase 1: K = 4 masks per clip over all 392 cells, cost `(CE + lam*tokens/1568)/(1+lam)`, leave-one-out advantage, per-cell ratio clipping, dual ascent, exploration floor 0.05 | `train_video_policy.py` |
| `<policy>@k`: per-slot top-k by logit, at the same tokens as random/entropy split | `eval_video.py --policy` |
| `<policy>_clip@k`, `entropy_split_clip@k`: the clip's top 8k regions, so frames compete for splits at the same total tokens | `eval_video.py`, `video_tokens._per_clip_topk` |
| `<policy>_native`: split where logit > 0 (the policy's own budget) | `eval_video.py` |
| Paired bootstrap (mean over k): policy vs random and entropy, policy per-clip vs entropy per-clip and vs per-slot | `eval_video.py` |

### Results (2026-12-22), in `runs/phase2_ucf101/`

**Policies.** Both are trained at ρ = 0.4, i.e. 10 splits per slot = 632 tokens.
- `vpolicy_rho0.4_f1.pt`: warm-start + 3 PPO epochs, 26 min (`phase3_policy_rho0.4_f1.log`).
- `vpolicy_ws_rho0.4_f1.pt`: warm-start only, 2 min (`phase3_policy_ws_rho0.4_f1.log`).

**Test set: all 3,783 split-1 test clips** (`eval_phase3.json`, `.png`, per-clip `.npz`; the baseline rows are
reused from Phase 2). This is the accuracy vs tokens curve for the checkpoint. Every column at a given row has the same
tokens, and the policy columns cost 2.0 GFLOPs more for selection:

| k / slot | tokens | GFLOPs | random | entropy | per-frame SPLIT (PPO) | warm-start only | entropy, per clip | SPLIT, per clip |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (all coarse) | 392 | 22.4 | 90.91 | 90.91 | 90.91 | 90.91 | 90.91 | 90.91 |
| 6 | 536 | 30.9 | 93.02 | 93.34 | 93.87 | 93.07 | 93.23 | **94.03** |
| 12 | 680 | 40.3 | 93.66 | **94.71** | 94.45 | 93.97 | 94.45 | 94.45 |
| 18 | 824 | 50.4 | 94.48 | 94.71 | 94.71 | 94.58 | **94.79** | 94.71 |
| 24 | 968 | 61.3 | 94.42 | 94.98 | 94.74 | 94.63 | **95.19** | 94.74 |
| 30 | 1112 | 72.9 | 95.32 | 95.35 | 95.06 | 95.29 | **95.45** | 95.24 |
| 36 | 1256 | 85.3 | 95.43 | 95.16 | 95.29 | 95.19 | 95.08 | **95.45** |
| 42 | 1400 | 98.5 | 95.19 | 95.16 | 95.37 | 95.16 | 95.16 | **95.48** |
| 49 (all fine) | 1568 | 114.8 | 95.35 | 95.35 | 95.35 | 95.35 | 95.35 | 95.35 |

"Per clip" splits the clip's top 8k regions wherever they fall, so frames compete for splits at the same total tokens.

Paired 95% CIs over clips, in points, averaged over k = 6..42 unless noted:

| comparison | gap | verdict |
| --- | --- | --- |
| per-frame SPLIT vs random | +0.28 [+0.04, +0.54] | **better** |
| per-frame SPLIT vs random, k ≤ 18 | +0.63 [+0.23, +1.03] | **better** |
| per-frame SPLIT vs entropy | +0.01 [-0.23, +0.27] | tie |
| per-frame SPLIT vs entropy, k = 6 only | +0.53 [-0.08, +1.14] | tie |
| PPO vs warm-start only | +0.23 [+0.00, +0.46] | borderline |
| warm-start only vs random | +0.06 [-0.20, +0.32] | tie |
| per-clip vs per-slot allocation, SPLIT | +0.09 [-0.05, +0.23] | tie |
| per-clip vs per-slot allocation, entropy | -0.01 [-0.09, +0.08] | tie |
| SPLIT per clip vs entropy per clip | +0.11 [-0.15, +0.36] | tie |

At equal compute, each curve is interpolated at RLT's GFLOPs, with the policy's selection cost included:

| GFLOPs (% of full) | RLT | entropy | per-frame SPLIT | SPLIT, per clip |
| --- | --- | --- | --- | --- |
| 37.2 (32%) | 94.26 | 94.25 | 94.13 | 94.22 |
| 53.5 (47%) | **95.00** | 94.79 | 94.72 | 94.72 |
| 68.4 (60%) | **95.45** | 95.20 | 94.88 | 94.96 |
| 81.4 (71%) | **95.40** | 95.22 | 95.18 | 95.35 |

**Native budget:** with logit > 0 the policy splits almost nothing (392 ± 2 tokens, max 449), so it scores exactly
all-coarse (90.91%). During PPO the sampled masks hit the 0.40 token budget on average, with each region split at
probability about 0.2. Almost no probability exceeds 0.5, though, so the deterministic rule never fires. The
Lagrangian controls the expected sampled budget, not the budget at deployment.

**Speed:** the 1-block selection is cheap in wall-clock time too. At k = 6 the policy runs at 156 clips/s and entropy
splitting (per clip) at 142, both measured in this run, so the coarse pass costs less than computing region entropies.
The other baseline clips/s in `eval_phase3.json` are copied from the Phase 2 run, which was measured under load, so
compare clips/s only within one run.

### Phase 3 verdict

The accuracy vs tokens curve for per-frame SPLIT is measured on the full test set. **The Phase 3 checkpoint is met.**
As a "no temporal" baseline it lands where Phase 1 did with a 1-block coarse pass:

- It beats random at equal tokens (+0.28 points on average, +0.63 at the low budgets) but ties entropy.
- PPO adds only about 0.2 points over the warm-start (borderline). The warm-start alone is no better than random.
- Letting frames compete for splits within a clip changes nothing (both ties). Without temporal information, the choice
  of frame doesn't matter on UCF101.
- At equal compute, RLT's temporal dropping beats per-frame SPLIT by 0.3-0.6 points at 47-71% of full compute. That gap
  is what temporal information is worth here, and the margin Phase 4's temporal policy has to win.

Carry into Phase 4:

1. Deploy at the trained budget: per-clip top-k or a calibrated threshold, not logit > 0.
2. Compare against the combined entropy + RLT heuristic. Per-frame SPLIT ≈ entropy and RLT is better than both, so the
   combination is the bar.
3. Expect learning to pay off at low budgets (≤ 50% compute), where the gaps above are largest.

## Phase 4: SPLIT-V (REUSE + GRU memory)

Goal from the proposal: add the REUSE action and GRU memory, run Stage A then Stage B PPO, and tune λ, ρ and the
entropy bonus. Then move to Something-Something v2. **Checkpoint: SPLIT-V curve at or above RLT on UCF101.**

### Design

- **REUSE = drop (the proposal's "true run-length" variant).** A reused region adds no token: the tokens it held in
  the previous slot stand for this slot too, with their run length and coverage weight extended, as in RLT. In VideoMAE every
  token attends to every other, so re-attending to a cached copy (the proposal's default) would save no compute.
- **Stage A is Phase 2's backbone.** Its random training masks already drop whole regions and single fine tokens, so
  it is adapted to REUSE-as-drop. It was not re-trained.
- **Policy (`splitv/splitv_policy.py`, 0.42M parameters).** It walks the 8 slots in order and picks REUSE, COARSE or SPLIT
  for each of the 49 regions (REUSE is not allowed in slot 0). For every region it sees:
  - the 1-block coarse-pass features and their change since the previous slot;
  - their change since the slot whose token it would reuse ("staleness");
  - SPLIT's cosine dissimilarity and RLT's four pixel-change scores;
  - its previous action, the kind of token it holds, and that token's age.

  One transformer layer mixes the regions of a slot, and a GRU per region carries memory across slots. Selection costs
  1.7 GFLOPs per clip (1.5% of a full forward pass) and is included in every SPLIT-V GFLOPs figure.
- **Stage B training (`splitv/train_splitv.py`).**
  1. Warm-start by imitating a heuristic: reuse regions whose four fine tubelets RLT finds static at threshold τ, then
     split the regions with the highest cosine dissimilarity until the clip reaches ρ·1568 tokens.
  2. PPO as in Phases 1 and 3: K = 4 rollouts, leave-one-out advantage, per-cell clipping, and dual ascent on λ. The
     behaviour policy is (1 − ε)·π + ε·uniform.
- **Deployment.** Each region takes argmax over actions of log π(a) − μ·tokens(a), with token costs (0, 1, 4).
  μ is calibrated on 512 training clips to hit each target fraction. This fixes Phase 3's problem, where the deterministic
  policy ignored the trained budget.

### Run

```bash
python -m splitv.train_splitv --rho 0.4 --reward kl --ws-tau 0.2 --ent-coef 0.001 --name splitv_rho0.4_kl.pt --amp  # 28 min
caffeinate -i python -m splitv.eval_video --amp --workers 1 --bs 8 --reuse phase4 --rerun rlt@ --tag phase4_final \
    --splitv runs/phase2_ucf101/splitv_rho0.4_kl.pt runs/phase2_ucf101/splitv_rho0.4_ent0.001.pt \
             runs/phase2_ucf101/splitv_rho0.4_ent0.01.pt                                                 # 20 min

# Final evaluation: 3 seeds of SPLIT-V, RL only and warm-start only, plus RL only with the label reward (~25 min each)
B="--rho 0.4 --ent-coef 0.001 --reward kl --ws-tau 0.2 --amp"
for s in 0 1 2; do x=$([ $s = 0 ] || echo _s$s)
  python -m splitv.train_splitv $B --seed $s --name splitv_rho0.4_kl$x.pt
  python -m splitv.train_splitv $B --seed $s --ws-epochs 0 --name splitv_rho0.4_kl_scratch$x.pt   # RL only
  python -m splitv.train_splitv $B --seed $s --rl-epochs 0 --name splitv_rho0.4_kl_wsonly$x.pt    # warm-start only
done
python -m splitv.train_splitv --rho 0.4 --ent-coef 0.001 --reward ce --ws-epochs 0 --amp --name splitv_rho0.4_ce_scratch.pt
R=runs/phase2_ucf101
caffeinate -i python -m splitv.eval_video --amp --workers 1 --bs 8 --reuse phase3 --rerun rlt@ --tag phase4_seeds \
    --taus 0.025 0.05 0.1 0.2 0.4 0.6 0.8 --match-rlt --perframe vpolicy_rho0.4_f1 \
    --splitv $R/splitv_rho0.4_{kl,kl_s1,kl_s2,kl_scratch,kl_scratch_s1,kl_scratch_s2,kl_wsonly,kl_wsonly_s1,kl_wsonly_s2,ce_scratch}.pt \
    --shuffle splitv_rho0.4_kl splitv_rho0.4_kl_scratch splitv_rho0.4_kl_wsonly                           # 80 min
caffeinate -i python -m splitv.eval_video --amp --workers 1 --bs 8 --reuse phase3 --tag phase4_perframe \
    --taus 0.025 0.05 0.1 0.2 0.4 --match-perframe --perframe vpolicy_rho0.4_f1 --shuffle \
    --splitv $R/splitv_rho0.4_{kl,kl_s1,kl_s2,kl_scratch,kl_scratch_s1,kl_scratch_s2}.pt                  # 45 min
python figures/make_figures.py                       # paper figures, see figures/README.md
python figures/qualitative.py --policy $R/splitv_rho0.4_kl.pt --tau 0.4
```

`--match-rlt` and `--match-perframe` set SPLIT-V's budgets on training clips only. They use RLT's mean token count at
each `--taus` value, or per-frame SPLIT's fixed counts at each `--ks` value. `--shuffle` limits the shuffled control to
the listed policies; with no names it skips the control. The pooled tests average each clip's correctness over all
budgets before the bootstrap.

The evaluation adds these baselines:
- `rlt_entropy_k<k>@tau<t>`: the combined APT + RLT heuristic. RLT's drops, then the k highest-entropy changed regions
  per slot are split and the other changed regions kept coarse.
- `rlt_cosine_tau<t>@r<f>`: SPLIT-V's own warm-start heuristic at each budget.
- `<policy>_shuffled@r<f>`: the policy's actions shuffled over each clip's cells. Same tokens per clip, random placement.

### Tuning runs (all at ρ = 0.4, 3 PPO epochs, about 21-28 min each)

| run | reward | warm-start τ | entropy bonus | what happened |
| --- | --- | --- | --- | --- |
| A `splitv_rho0.4_ent0.01` | CE to label | 0.1 | 0.01 | Policy entropy rose to 1.03 (maximum 1.10): sampling became nearly uniform, and the mode swung between epochs |
| B `splitv_rho0.4_ent0.001` | CE to label | 0.1 | 0.001 | Stable (entropy about 0.2), but the policy coarsened most cells at low budgets (64% at 39% of the tokens) and reused only 10-16% |
| D `splitv_rho0.4_kl` | KL to the full-token prediction, T = 2 | 0.2 | 0.001 | Reuses 23-63% of cells and almost never coarsens above 45% of the tokens |

Runs A and B fail the proposal's own go/no-go check ("is the reuse action being used?"). They sit below RLT at every
budget up to 66%, by −0.16 to −0.66 points (CIs span 0). The cause is the reward. On training clips the backbone is
99.5% correct, so the label's cross-entropy barely changes between masks, and PPO cannot learn the reuse vs coarse
trade-off. Run D replaces it with distillation to the backbone's own all-token prediction at temperature 2, which still
measures what a mask loses when the label is right. It also starts from a warm-start that reuses more (τ = 0.2).
Run D changed both at once. The final evaluation below settles which one matters: the reward. λ stayed small (at most 0.31)
because the budget was easy to meet. Only ρ = 0.4 was trained. The calibrated μ covers 23-90% of the tokens.

### First evaluation (single seed, `eval_phase4_final.*`)

The first evaluation of run D had one seed and fixed budgets from 30% to 76% of the tokens, with RLT only down to
τ 0.4. Against RLT, SPLIT-V's 95% CIs included 0 at every budget: +0.37 [−0.16, +0.93] at 39% and +0.34 [+0.00, +0.71]
at 53%. Against its own warm-start heuristic it was +0.14 [−0.13, +0.41], so the gain could not be credited to RL.
Above about half the tokens UCF101 is saturated: RLT at τ 0.1 scores 95.45, above the 95.35 that all tokens get.
The final evaluation therefore adds the low-budget range, three seeds, and the runs needed to separate RL from imitation.

### Final evaluation (2026-12-22): 3 seeds, budgets matched on training clips (`eval_phase4_seeds.*`, `eval_phase4_perframe.*`)

What was trained. Each run takes about 25 min, and every variant has three seeds, 0, 1 and 2 (seed 0 has no file suffix):

| variant | training | what it isolates |
| --- | --- | --- |
| SPLIT-V | 1 warm-start epoch, then 3 PPO epochs with the KL reward (run D's recipe) | the full method |
| RL only | `--ws-epochs 0`: PPO from a random policy | RL without imitation |
| warm-start only | `--rl-epochs 0`: imitation of the heuristic | imitation without RL |
| RL only, label reward | `--ws-epochs 0 --reward ce`, seed 0 only | the reward |

How budgets are matched:
- **Against RLT (`--match-rlt`).** RLT's mean token count is measured at τ = 0.025 to 0.8 on the 512 training clips
  used for calibration. μ is then set so SPLIT-V uses the same count on those clips. τ 0.6 and 0.8 are new. They cut
  tokens to 24-30%, where UCF101 is no longer saturated. On the test clips SPLIT-V then uses 1-3% fewer tokens than RLT
  in every pair.
- **Against per-frame SPLIT (`--match-perframe`).** A second evaluation calibrates μ to per-frame SPLIT's fixed budgets
  (536 to 1,400 tokens). On the test clips SPLIT-V then uses
  0.4-2.2% more tokens than per-frame SPLIT. Near these budgets, the slope of either curve puts those extra tokens
  at no more than about 0.05 points.
- No budget is set on test clips.

Statistics:
- For each clip, correctness is averaged over the 3 seeds. Curve-level tests also average over the 7 budgets.
- A paired bootstrap over the 3,783 test clips (2,000 resamples) then gives the 95% CI.
- The CI covers clip sampling only. The gap for each seed is listed separately; the seeds differ by at most 0.48
  points of gap at any budget.

**SPLIT-V vs RLT** (Figure 2, left). SPLIT-V's accuracy is the seed mean, with the range over seeds in brackets; bold
gaps have a CI above 0.

| RLT τ | RLT tokens | RLT | SPLIT-V tokens | SPLIT-V (seed range) | gap [95% CI] | gap per seed |
| --- | --- | --- | --- | --- | --- | --- |
| 0.8 | 372 | 91.57 | 367 | 93.22 (93.05-93.44) | **+1.66 [+0.99, +2.36]** | +1.48, +1.61, +1.88 |
| 0.6 | 468 | 93.07 | 457 | 94.14 (93.92-94.32) | **+1.07 [+0.54, +1.67]** | +0.85, +1.24, +1.11 |
| 0.4 | 610 | 94.26 | 593 | 94.58 (94.53-94.63) | +0.32 [−0.14, +0.80] | +0.32, +0.26, +0.37 |
| 0.2 | 838 | 95.00 | 815 | 95.12 (94.95-95.35) | +0.11 [−0.22, +0.48] | +0.34, +0.05, −0.05 |
| 0.1 | 1029 | 95.45 | 1006 | 95.41 (95.19-95.61) | −0.04 [−0.31, +0.21] | +0.16, −0.03, −0.26 |
| 0.05 | 1190 | 95.40 | 1173 | 95.37 (95.35-95.37) | −0.04 [−0.26, +0.18] | −0.03, −0.03, −0.05 |
| 0.025 | 1326 | 95.19 | 1310 | 95.36 (95.32-95.43) | +0.17 [−0.04, +0.39] | +0.13, +0.13, +0.24 |

**SPLIT-V vs per-frame SPLIT** (Figure 2, right), with SPLIT-V calibrated to each of per-frame SPLIT's budgets:

| per-frame k | its tokens | per-frame SPLIT | SPLIT-V tokens | SPLIT-V (seed range) | gap [95% CI] | gap per seed |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 536 | 93.87 | 548 | 94.51 (94.42-94.61) | **+0.64 [+0.10, +1.23]** | +0.56, +0.63, +0.74 |
| 12 | 680 | 94.45 | 694 | 94.70 (94.53-95.00) | +0.26 [−0.23, +0.76] | +0.56, +0.08, +0.13 |
| 18 | 824 | 94.71 | 840 | 95.23 (95.06-95.43) | **+0.52 [+0.08, +0.95]** | +0.71, +0.50, +0.34 |
| 24 | 968 | 94.74 | 987 | 95.36 (95.19-95.48) | **+0.62 [+0.21, +1.00]** | +0.74, +0.66, +0.45 |
| 30 | 1112 | 95.06 | 1132 | 95.34 (95.29-95.40) | +0.28 [−0.06, +0.61] | +0.34, +0.24, +0.26 |
| 36 | 1256 | 95.29 | 1270 | 95.34 (95.27-95.43) | +0.04 [−0.25, +0.33] | −0.03, +0.03, +0.13 |
| 42 | 1400 | 95.37 | 1406 | 95.35 (95.27-95.43) | −0.03 [−0.29, +0.25] | −0.11, −0.03, +0.05 |

The RLT-matched evaluation gives a second, stricter check. There SPLIT-V used 2-15% fewer tokens than the per-frame
budget it was paired with, and its curve-level gap was +0.23 [−0.03, +0.46].

**Curve-level tests** (Figure 3). Per-clip accuracy is averaged over the 7 budgets before the paired bootstrap:

| comparison | gap [95% CI] | verdict |
| --- | --- | --- |
| SPLIT-V vs RLT | +0.46 [+0.24, +0.71] | **better** |
| SPLIT-V vs per-frame SPLIT | +0.33 [+0.08, +0.58] | **better** |
| SPLIT-V vs warm-start only: what PPO adds | +0.25 [+0.04, +0.44] | **better** |
| SPLIT-V vs RL only: what the warm-start adds | +0.10 [−0.05, +0.24] | tie |
| SPLIT-V vs the same actions at random places (seed 0) | +0.71 [+0.42, +1.00] | **better** |
| RL only vs RLT | +0.37 [+0.15, +0.61] | **better** |
| RL only vs per-frame SPLIT | +0.33 [+0.07, +0.57] | **better** |
| warm-start only vs RLT | +0.22 [−0.06, +0.51] | tie |
| RL only: distillation vs label reward (3 seeds vs 1) | +0.31 [+0.09, +0.55] | **better** |
| RL only with the label reward vs RLT (1 seed) | +0.06 [−0.24, +0.36] | tie |

**Where learning helps** (Figure 5). Each variant's gap to RLT at RLT's budgets, as seed means in points:

| RLT τ (tokens) | SPLIT-V | RL only | warm-start only | warm-start heuristic (its tokens) |
| --- | --- | --- | --- | --- |
| 0.8 (372) | +1.66 | +1.58 | +0.83 | +0.85 (359) |
| 0.6 (468) | +1.07 | +0.71 | +0.36 | +0.16 (440) |
| 0.4 (610) | +0.32 | +0.23 | +0.03 | +0.29 (561) |
| 0.2 (838) | +0.11 | +0.13 | +0.17 | +0.19 (862) |
| 0.1 (1029) | −0.04 | −0.13 | −0.09 | −0.05 (1007) |
| 0.05 (1190) | −0.04 | −0.05 | +0.01 | cannot reach this budget |
| 0.025 (1326) | +0.17 | +0.11 | +0.21 | cannot reach this budget |

The heuristic reuses every region that RLT finds static, so it cannot spend more than about 1,000 tokens. It is
compared only where its token count is within 10% of RLT's.

**Equal compute.** SPLIT-V's 1.7 GFLOPs of selection is included. Each curve is interpolated at RLT's GFLOPs:

| RLT τ | GFLOPs (% of full) | RLT | SPLIT-V (3-seed mean) | per-frame SPLIT |
| --- | --- | --- | --- | --- |
| 0.6 | 27.7 (24%) | 93.07 | 94.09 | below its range |
| 0.4 | 37.2 (32%) | 94.26 | 94.60 | 94.13 |
| 0.2 | 53.5 (47%) | 95.00 | 95.15 | 94.72 |
| 0.1 | 68.4 (60%) | 95.45 | 95.40 | 94.88 |
| 0.05 | 81.4 (71%) | 95.40 | 95.36 | 95.18 |

At τ 0.8, RLT's 21.8 GFLOPs is below SPLIT-V's cheapest point. That point, at 22.8 GFLOPs, still scores higher
(93.22) than RLT at 27.7 GFLOPs (93.07).

**Wall-clock** (batch 8, MPS, padded batches):
- At equal tokens, SPLIT-V's throughput matches RLT's from 38% of the tokens up: 107 against 107 clips/s at about 600
  tokens, and 86 against 86 at about 820.
- At the two lowest budgets it is 3-9% slower (126 against 130 clips/s, 140 against 153). There the 1.7 GFLOPs of
  selection is a larger share of the work.
- At equal accuracy SPLIT-V is faster: 93.22% at 140 clips/s, against RLT's 93.07% at 130.
- SPLIT-V's token count also varies less from clip to clip than RLT's (std 64-249 against 172-353), so padded batches
  waste less.

### Phase 4 verdict

**On UCF101 the checkpoint is met, and H1 holds against RLT.** At matched token budgets, SPLIT-V beats both RLT
and per-frame SPLIT over the whole curve, and every seed does so on its own. The gain over RLT needs RL.

1. **SPLIT-V beats RLT at matched token budgets:** +0.46 [+0.24, +0.71] over the whole curve, with every seed ahead.
   - The gain is largest at low budgets, where UCF101 is not yet saturated: +1.66 points at 24% of the tokens and
     +1.07 at 30%. Each seed is ahead there by 0.85 to 1.88 points.
   - From about half the tokens up, SPLIT-V and RLT are both within 0.35 points of the all-token accuracy (95.35),
     and SPLIT-V ties RLT.
   - At equal compute, with selection counted, the picture is the same.
2. **SPLIT-V beats per-frame SPLIT at matched budgets:** +0.33 [+0.08, +0.58] over the curve.
   - Each seed is ahead on its own: +0.40, +0.30 and +0.30, each with a CI above 0.
   - The gap is +0.52 to +0.64 at 34%, 53% and 62% of the tokens (+0.26 at 43%) and closes at 80-90%.
   - SPLIT-V's budgets come out 0.4-2.2% above per-frame SPLIT's on the test clips, worth at most about 0.05 points.
   - Much of this gap comes from the reuse action rather than from learning. The warm-start heuristic, which also
     reuses, is 0.76 points above per-frame SPLIT at the lowest budget (94.63 at 522 tokens, against 93.87 at 536).
     Phase 6's reuse ablation (H3) measures this directly.
3. **RL gets credit for the gain.**
   - PPO adds +0.25 [+0.04, +0.44] over the same policy trained by imitation alone, at the same budgets. The
     imitation-only policies use as many tokens or slightly more.
   - Imitation alone does not significantly beat RLT: +0.22 [−0.06, +0.51].
   - RL alone, starting from a random policy with no imitation, does beat RLT: +0.37 [+0.15, +0.61]. It ends within
     0.1 points of the full method (+0.10 [−0.05, +0.24]). The warm-start makes training easier, but the gain does not
     depend on it.
   - Learning helps most at low budgets (Figure 5). At 30% of the tokens the gap to RLT is +1.07 with PPO, +0.36 after
     imitation alone, and +0.16 for the heuristic that was imitated.
   - Where tokens go matters: the same actions at random places lose 0.71 points.
4. **The reward is what makes RL work.**
   - With the label as reward, RL alone only ties RLT (+0.06, 1 seed).
   - The distillation reward (KL to the all-token prediction) beats the label reward by +0.31 [+0.09, +0.55].
   - This answers the question run D left open: run D changed the reward and the warm-start τ at the same time. Since
     RL alone matches the full method with no warm-start at all, the reward is what matters.

What these results do not show:
- **Only one dataset.** UCF101 is mostly about appearance and is saturated: RLT at τ 0.1 beats all tokens.
  Something-Something v2, the second dataset in H1, needs a registered download from Qualcomm under its license
  (about 19 GB). Once it is in `data/raw/` it needs a loader and its own Stage A. H2 (moving camera) is Phase 5.
- **One training budget.** All policies were trained at ρ = 0.4 and reach other budgets through μ. The ρ = 0.6 and
  budget-conditioned (H4) policies belong to Phase 6.
- **Seed variance is reported, not tested.** The CIs cover clip sampling, with the 3 seeds averaged.
- **The label-reward ablation has one seed.**
- **The comparison with the warm-start heuristic is not token-matched** at most budgets, because the heuristic cannot
  reach them. It is shown per budget in Figure 5, and not as a pooled test.
- **The lowest budgets cost more compute.** There SPLIT-V uses 1.0 GFLOPs more than RLT at τ 0.8 and 0.3 more at
  τ 0.6, because of selection.

## Phase 5: moving camera (H2), part A on UCF101

H2 from the proposal: *the advantage over RLT is largest on moving-camera video*. Part A splits the UCF101 test set by
estimated camera motion and reuses every per-clip result from Phases 4 and 6, so it needs no new training or GPU
evaluation. Part B (HMDB51, whose clips carry camera-motion labels) was not run.

### Run

```bash
python -m splitv.camera_motion --check                          # recovers synthetic shifts / zooms to 0.02 px
caffeinate -i python -m splitv.camera_motion --workers 8 --bs 16   # 3,783 test clips + 1,000 training videos, CPU
python figures/phase5.py                     # fig11_camera into figures/, numbers into figures/phase5_numbers.md
FIG_LAYOUT=neurips python figures/phase5.py  # the same figure at 5.5 in into paper/figures/
```

### What is implemented

- **`splitv/camera_motion.py`** estimates global motion the way video encoders do, with no new dependency (no
  OpenCV). It works on the exact view the model sees: the centre 16-frame clip at stride 4, with the centre 224 crop
  downscaled to 112 px grayscale.
  - Between consecutive frames it fits one affine motion to the whole image by robust, coarse-to-fine Gauss–Newton
    alignment (28, 56 and 112 px; Geman–McClure weights), so the actor is down-weighted.
  - A pair's motion is the mean displacement of that field in pixels of the 224 crop. A clip's motion is the median
    over its 15 pairs (px per frame step, where one step = 4 raw frames = 0.16 s).
  - Failed fits (displacements over half the crop or NaN: 15 of about 71,000 pairs) are left out.
  - The whole run takes about 3 minutes on CPU (8 decoding workers).
- **Groups are fixed on training data.** Test clips are split at the terciles of 1,000 training videos:
  - still camera: ≤ 0.30 px/step;
  - moving camera: ≥ 3.19 px/step.
- **Checked by eye** (contact sheet of the extremes and threshold neighbours):
  - The lowest clips are fixed-camera shots (Billiards, 0.00 px).
  - Still-camera clips with a moving actor (ApplyLipstick, TableTennisShot) stay under 0.3 px, so the robust fit
    ignores the actor.
  - The highest clips are CliffDiving whip pans (over 30 px/step).
- **`figures/phase5.py`** writes the camera-group analysis (fig11) and `figures/phase5_numbers.md`.
  - Paired gaps to RLT use RLT's seven budgets.
  - Gaps at equal tokens within each group interpolate RLT's curve on the group's clips at SPLIT-V's token count.
  - The moving-minus-still difference is also stratified by the per-class static thirds of Phase 6.
  - It reports the cost of removing reuse per group.

### Results (2026-12-23), in `figures/phase5_numbers.md`

| group (test clips) | median motion | tokens at τ 0.4 budget, SPLIT-V / RLT | SPLIT-V reuse / coarse / split | gap to RLT, 7 budgets | gap at the 3 lowest | gap at equal tokens within group |
| --- | --- | --- | --- | --- | --- | --- |
| still camera (1,191) | 0.02 px | 500 / 369 | 0.63 / 0.07 / 0.30 | +1.06 [+0.57, +1.59] | +2.01 [+0.99, +3.04] | +0.41 [−0.06, +0.85] |
| middle (1,364) | 1.20 px | 624 / 592 | 0.50 / 0.13 / 0.37 | +0.42 [+0.04, +0.81] | +0.95 [+0.18, +1.74] | +0.24 [−0.14, +0.57] |
| moving camera (1,228) | 7.00 px | 650 / 863 | 0.44 / 0.20 / 0.37 | −0.07 [−0.41, +0.24] | +0.12 [−0.55, +0.71] | +0.16 [−0.14, +0.57] |

- **Moving minus still,** gap to RLT: −1.13 [−1.76, −0.53] over all budgets and −1.89 [−3.14, −0.70] at the 3
  lowest. Within the static thirds of classes it is −0.62 [−1.37, +0.14] and −0.87 [−2.34, +0.65].
- **On moving-camera clips SPLIT-V ties RLT with fewer tokens:** 893 vs 1,058 over the curve, 524 vs 681 at the 3
  lowest budgets.
  - With 415 tokens it scores 92.29, against 91.45 for RLT's sparsest setting there, which needs 515.
- **Cost of removing reuse** (all six reachable budgets):
  - still camera: +0.49 [+0.06, +0.95];
  - middle: +0.50 [+0.23, +0.78];
  - moving camera: +0.30 [−0.05, +0.64];
  - moving minus still: −0.20 [−0.76, +0.35].
- **Camera motion and scene go together.** Of the still-camera clips, 736 of 1,191 are in the most static third of
  classes. Of the moving-camera clips, 790 of 1,228 are in the most moving third.

### Attempted improvement: motion-compensated reuse test (development check, training videos only)

The idea comes from codecs, which compare a block with the motion-compensated reference rather than with the same
position. `splitv/motion_comp.py` implements that for RLT's test: frame 2t−2 is warped onto frame 2t+1 by the composed
camera motion before comparing.
- Clips whose motion stays under 0.5 px are left unwarped, so they get exactly RLT's score.
- A synthetic 6 px/frame pan is recovered exactly, and the share of tubelets kept at τ 0.4 falls from 27.8% to 8.5%.
- `splitv/mc_check.py` compares compensated RLT with RLT on the 1,000 training videos (3.4 min). The measures are KL
  from the all-token prediction and top-1 agreement with it, at equal tokens within each camera third.

| group | KL gain (RLT − compensated; > 0 = better) | top-1 agreement gain |
| --- | --- | --- |
| still camera | +0.0010 [+0.0003, +0.0018] | +0.04 [+0.01, +0.08] |
| middle | +0.0000 [−0.0021, +0.0019] | +0.01 [−0.27, +0.33] |
| moving camera | −0.0001 [−0.0029, +0.0023] | −0.24 [−0.61, +0.02] |

**No gain, so it was not added to SPLIT-V, and the test set was not used.**
- Compensation drops more tubelets on moving-camera clips (for example 1,050 instead of 1,149 at τ 0.2) but loses as
  much fidelity, so it stays on the same curve.
- The cause is the backbone. A dropped cell is covered by the token kept at the *same* position, with its run length
  and coverage extended (`video_vit.run_lengths`). After a pan, that token shows content that has moved away.
- Reuse that follows the camera needs a backbone whose run-length encoding can follow motion. One option is to shift a
  held token's position embedding along the camera path. That means retraining Stage A, then SPLIT-V, then
  evaluating: about 5 hours, with an uncertain payoff.

### Phase 5 verdict (part A)

**H2 is not supported on UCF101. The advantage over RLT is largest on still-camera clips, not moving-camera ones.**

1. **The premise holds: pixel tests mistake camera motion for content.** RLT spends 2.3× as many tokens on a
   moving-camera clip as on a still one (863 vs 369). SPLIT-V spends 1.3× (650 vs 500), and on moving-camera clips
   it uses coarse tokens instead of reuse (20% coarse vs 7%; 44% reuse vs 63%).
2. **The payoff is not more accuracy on moving-camera clips.** There SPLIT-V only ties RLT, with 16-23% fewer
   tokens. The tokens it saves go to still-camera clips, where RLT's budget is too small. That is where the accuracy
   gain shows up (+1.06, and +2.01 at low budgets).
3. **At equal tokens within each group the gaps are similar** (+0.41, +0.24 and +0.16), with no clear trend. So the
   moving-vs-still difference at the same overall budget is mostly about where each method puts its tokens. It does
   not show that SPLIT-V is better per token on still scenes.
4. **Not separable from scene content here.** Camera groups overlap strongly with how static a class is, and within
   class thirds the difference is no longer significant. HMDB51's camera labels (part B) would be the direct test.

## Phase 6: ablations, budget conditioning, per-class analysis, policy overhead

Goal from the proposal: ablate no reuse, no memory, no warm-start and budget-conditioned vs fixed policies; measure
the policy's overhead; show the chosen splits over time; produce an ablation table and a short demo video.

Phase 5 part A (moving camera on UCF101) is above. Part B (HMDB51) was not run.

### Run

```bash
B="--ent-coef 0.001 --reward kl --ws-tau 0.2 --amp"   # the Phase 4 recipe; 25-40 min per run
for s in 0 1 2; do sfx=$([ $s = 0 ] && echo "" || echo _s$s)
  python -m splitv.train_splitv $B --rho 0.4 --no-reuse  --seed $s --name splitv_rho0.4_kl_noreuse$sfx.pt
  python -m splitv.train_splitv $B --rho 0.4 --no-memory --seed $s --name splitv_rho0.4_kl_nomem$sfx.pt
done
python -m splitv.train_splitv $B --rho 0.25 --seed 0 --name splitv_rho0.25_kl.pt
python -m splitv.train_splitv $B --rho 0.6  --seed 0 --name splitv_rho0.6_kl.pt
python -m splitv.train_splitv $B --rho 0.4 --rho-set 0.25 0.4 0.6 --seed 0 --name splitv_cond_kl.pt

R=runs/phase2_ucf101
caffeinate -i python -m splitv.eval_video --amp --workers 1 --bs 8 --reuse phase4_seeds --tag phase6_ablation \
  --taus 0.025 0.05 0.1 0.2 0.4 0.6 0.8 --match-rlt --perframe vpolicy_rho0.4_f1 --shuffle \
  --splitv $R/splitv_rho0.4_kl_{noreuse,noreuse_s1,noreuse_s2,nomem,nomem_s1,nomem_s2}.pt        # 35 min
caffeinate -i python -m splitv.eval_video --amp --workers 1 --bs 8 --reuse phase4_seeds --tag phase6_budget \
  --taus 0.025 0.05 0.1 0.2 0.4 0.6 0.8 --splitv-fracs 0.25 0.4 0.6 --shuffle \
  --splitv $R/splitv_rho0.4_kl{,_s1,_s2}.pt $R/splitv_rho0.25_kl.pt $R/splitv_rho0.6_kl.pt $R/splitv_cond_kl.pt  # 1.7 h
caffeinate -i python -m splitv.time_breakdown --amp --limit 512 --bs 8      # on an idle machine
python figures/phase6.py                      # fig7-9 into figures/, numbers into figures/phase6_numbers.md
FIG_LAYOUT=neurips python figures/phase6.py   # the same figures at 5.5 in into paper/figures/
```

### What is implemented

- **Ablation flags.** These are stored in the checkpoint, so `load_splitv` rebuilds the right policy.
  - `--no-reuse` masks REUSE in every slot, and the warm-start heuristic never reuses.
  - `--no-memory` drops the GRU state and every input about earlier decisions: previous action, held token, its age
    and its staleness. Each slot sees only its own coarse-pass features and their change since the previous slot.
  - `--rho-set 0.25 0.4 0.6` makes the policy budget-conditioned. ρ enters as an input embedding, each clip draws ρ
    from the set, and dual ascent keeps one λ per value. At deployment `set_budget` picks ρ, and μ is calibrated as
    usual.
- **`figures/phase6.py`** writes the ablation figure (fig7), the per-class figure (fig8), the timing figure (fig9) and
  every number below to `figures/phase6_numbers.md`.
  - An ablation counts at a budget only if its test tokens are within 5% of the full method's.
  - Classes are ordered by how static they are: the share of fine tubelets that RLT drops at τ 0.1. This is a pixel
    statistic, independent of either method's decisions.
- **`splitv/time_breakdown.py`** times patch embedding, selection, token gathering and the transformer, each closed by
  a device sync. It covers all tokens, RLT and SPLIT-V at two matched budgets.
- **`figures/tokenizer_video.py`** renders the side-by-side demo video in `figures/demo/`.
  The paper's demo is `figures/demo/pexels_tokenizers.mp4`, rendered from `splitv/pexels.mp4`. That is a 14 s 4K
  skiing clip with the camera following the skier, by Adrien Jacta on Pexels (free license; credit given, though not
  required): https://www.pexels.com/video/ski-montagne-skier-piste-de-ski-4274798/. At 608 tokens per clip, every
  method keeps the all-token prediction, Skiing (0.88 to 0.94), on all 6 clips. Publish the rendered demo, not the
  raw clip.
- **`eval_video.py`**: the summary plot now cycles its colours. With more than six policies it used to crash after
  saving the results.

### Results (2026-12-23, Apple M5, bf16), in `figures/phase6_numbers.md`

**Ablations.** Every row is the mean of three seeds unless marked. The pooled gaps are paired bootstraps over the
3,783 test clips at RLT's seven budgets.

| Variant | 24% (372) | 30% (468) | 39% (610) | gap to full SPLIT-V | gap to RLT |
| --- | --- | --- | --- | --- | --- |
| RLT | 91.57 | 93.07 | 94.26 | −0.46 [−0.71, −0.24] | – |
| SPLIT-V (full) | 93.22 | 94.14 | 94.58 | – | +0.46 [+0.24, +0.71] |
| w/o reuse | n/a (≥ 392 tokens) | 92.50 | 94.04 | −0.43 [−0.65, −0.22] (6 budgets) | −0.17 [−0.45, +0.10] |
| w/o memory | 93.08 | 93.98 | 94.70 | −0.09 [−0.24, +0.06] | +0.38 [+0.15, +0.62] |
| w/o warm-start (RL only) | 93.14 | 93.79 | 94.49 | −0.10 [−0.24, +0.05] | +0.37 [+0.15, +0.61] |
| w/o RL (warm-start only) | 92.40 | 93.44 | 94.29 | −0.25 [−0.44, −0.04] | +0.22 [−0.06, +0.51] |
| label reward, RL only (1 seed) | 92.07 | 93.63 | 94.18 | −0.40 [−0.66, −0.15] | +0.06 [−0.24, +0.36] |

- **Without reuse, the policy has no low end.** It needs at least 392 tokens (every region coarse) and scores 90.91
  there, below RLT's 91.57 with 372. At 30% of the tokens it keeps 95% of its region-slots coarse and loses 1.64
  points to the full method. From 51% of the tokens up it loses at most 0.15.
- **Memory changes the action mix slightly** (49% vs 52% reuse at 39% of the tokens, and 18% vs 13% coarse), but not
  the accuracy. The per-seed gaps are +0.07, −0.19 and −0.15.

**Budget conditioning (H4).** Top-1 at three budgets, each reached by calibrating μ on training clips.

| Policy | 25% | 40% | 60% |
| --- | --- | --- | --- |
| RLT (interpolated) | 92.01 | 94.37 | 95.27 |
| trained at the target ρ (1 seed each) | 93.60 | 94.63 | 95.37 |
| ρ = 0.4 + μ, seed 0 | 93.34 | 94.63 | 95.45 |
| ρ = 0.4 + μ, 3 seeds | 93.72 | 94.53 | 95.35 |
| budget-conditioned + μ (1 seed) | 93.50 | 94.58 | 95.16 |

- Conditioned minus trained at target: −0.11 [−0.74, +0.50], −0.05 [−0.50, +0.40] and −0.21 [−0.58, +0.13].
- The ρ = 0.4 policy (3 seeds) minus trained at target: +0.11 [−0.41, +0.66] at 25%, and −0.03 [−0.32, +0.26] at
  60%.
- Seeds of the ρ = 0.4 policy range from 93.34 to 94.05 at 25%. That spread is larger than any gap between recipes.

**Per class (H3).** SPLIT-V is calibrated to RLT τ 0.4's budget (593 vs 610 test tokens). Classes are split into
thirds by how static they are.

- **Reuse follows motion.** SPLIT-V's reuse share tracks how static the class is: Spearman +0.96 [+0.94, +0.98].
  - Reuse is 64-70% in PlayingPiano, WritingOnBoard and Typing.
  - It is 39-44% in Swing, Punch and Rafting.
- **Splits, depending on how they are counted.**
  - Among re-encoded regions, the split share is higher on static classes: +0.82 [+0.74, +0.87].
  - As a share of all region-slots, splits are higher on moving classes: −0.84 [−0.89, −0.76], 37% vs 32% between
    the extreme thirds. There, the policy spends its extra coarse tokens (18% vs 9%).
- **The budget per clip.**
  - RLT's class means range from 277 to 1,162 tokens. SPLIT-V's range from 390 to 707.
  - Averaged over the 7 budgets, SPLIT-V uses 13% fewer tokens than RLT on the most moving third and 15% more on the
    most static.
- **Gap to RLT by third.**
  - Most moving: −0.14 [−0.46, +0.18].
  - Middle: +0.68 [+0.23, +1.13].
  - Most static: +0.85 [+0.43, +1.30].
  - At the 3 lowest budgets: −0.04, +1.44 and +1.65.
- **Cost of removing reuse, by third** (most moving / middle / most static):
  - At the two lowest budgets it can reach: +0.81 [+0.17, +1.47], +1.47 [+0.74, +2.25] and +1.00 [+0.22, +1.79].
  - From 51% of the tokens up: +0.06 [−0.22, +0.36], +0.64 [+0.30, +1.02] and −0.35 [−0.66, −0.04]. On the most
    static third the variant without reuse is ahead.

**Policy overhead** (`runs/phase2_ucf101/timing_breakdown.json`): 496 test clips, batch 8, measured on an idle
machine. Each stage is closed by a device sync. Times are milliseconds per clip.

| method | tokens (padded) | embed | select | gather | transformer | total |
| --- | --- | --- | --- | --- | --- | --- |
| all tokens | 1568 (1568) | 1.82 | 0.03 | 0.73 | 11.90 | 14.49 |
| RLT τ 0.4 | 598 (984) | 1.82 | 0.27 | 0.51 | 7.24 | 9.84 |
| SPLIT-V at RLT τ 0.4's budget | 592 (750) | 1.82 | 1.80 | 0.42 | 5.26 | 9.30 |
| RLT τ 0.8 | 362 (600) | 1.82 | 0.26 | 0.36 | 4.17 | 6.61 |
| SPLIT-V at RLT τ 0.8's budget | 362 (449) | 1.81 | 1.70 | 0.30 | 3.08 | 6.90 |

- **Selection takes about 1.5 ms per clip more than RLT's pixel test.** That is 19% of SPLIT-V's time at 38% of the
  tokens and 25% at 23%.
- **Smaller padding pays it back at 38% of the tokens, but not quite at 23%.** SPLIT-V's token count varies less
  between clips, so its batches pad to fewer tokens. That makes it 5% faster at 38% of the tokens and 4% slower at
  23%.
- **With variable-length attention, SPLIT-V would be about 1.5 ms per clip slower at equal tokens.** Padding would
  disappear for both methods, leaving only the selection difference.
- The accuracies of this 496-clip subset are not reported; use the full evaluations.

### Phase 6 verdict

1. **Reuse carries the gain over RLT.**
   - Without it SPLIT-V loses 0.43 [0.22, 0.65] points and no longer beats RLT.
   - Coarse tokens are no substitute at low budgets.
   - This settles the question Phase 4 left open. Without reuse, SPLIT-V only ties per-frame SPLIT: +0.10
     [−0.12, +0.29], against +0.32 [+0.07, +0.57] for the full method measured the same way (each per-frame budget
     paired with the nearest RLT-matched one). Per seed that is +0.11, +0.17 and +0.00. The reuse action is what
     separates the two.
2. **H3 holds only in part.**
   - Reuse does supply the savings on static scenes: its share follows how static the class is, ρ = +0.96.
   - Its accuracy value does not concentrate on static classes. Removing it costs every third at low budgets, and on
     the most static third it slightly hurts at high budgets.
   - Splits in absolute terms do go more to motion-heavy classes, as H3 predicts. But of the regions it re-encodes,
     the policy splits a larger share on static classes.
3. **Memory adds nothing measurable on UCF101's 16-frame clips (sub-question 3).**
   - With eight slots, a reused token is at most seven slots old.
   - Each slot already sees its change since the previous slot, which is RLT's evidence.
   - Longer clips would be the real test.
4. **H4 holds, and it is not needed.**
   - The budget-conditioned policy is within 0.21 points of policies trained at each target (CIs within ±0.74). That
     is far inside the 1-point margin.
   - The single ρ = 0.4 policy with the calibrated cost knob does just as well. SPLIT names budget conditioning as
     future work; for SPLIT-V the cost knob already provides it.
5. **The policy's overhead is small in FLOPs but visible in time.** Selection costs 1.5 ms per clip more than RLT.
   On MPS, smaller padding hides that at mid budgets, but not at the lowest.
6. **Splits over time and the demo.** `fig6_qualitative` and the side-by-side video in `figures/demo/` show the
   chosen actions slot by slot.

What these results do not show:
- **Only one dataset** (as in Phase 4). The moving-camera test (H2) ran on UCF101 only (Phase 5 part A); HMDB51 and
  SSv2 were not run.
- **The ρ = 0.25, ρ = 0.6 and budget-conditioned policies have one seed each.** Seed spread at 25% (0.7 points) is
  larger than the gaps between them, so small differences are not resolved.
- **The thirds are defined by RLT's own static statistic.** It is a pixel measure. It is not camera motion, which is
  H2's subject.
- **Timing is on MPS with padded batches**, as in Phase 4.

## License

The code is under the MIT license (see `LICENSE`). The MIT license does not cover:
- **Datasets.** UCF101, and SSv2 or HMDB51 if added later, keep their own terms. None of them are in this repo.
- **Pretrained weights.** The VideoMAE checkpoint `MCG-NJU/videomae-small-finetuned-kinetics` is downloaded from
  Hugging Face under its own license. Checkpoints trained here (`*.pt`) are not in the repo.
- **Videos.** The demo in `figures/demo/pexels_*` is rendered from a clip by Adrien Jacta, which stays under the
  Pexels license: https://www.pexels.com/license/. `splitv/test.mp4` and its renders are not covered either.
- **The paper** (`paper/`), which carries the license chosen for it on arXiv.

# split-v
