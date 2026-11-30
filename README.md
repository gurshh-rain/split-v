# SPLIT-V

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
# split-v
