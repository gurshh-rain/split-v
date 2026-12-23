# Phase 6 numbers (from eval_phase6_ablation and eval_phase6_budget)

## Ablations at RLT's budgets

Accuracy is the seed mean; tokens are mean test tokens; gap is to full SPLIT-V at the same calibrated budget (paired, 95% CI). Unmatched budgets (tokens more than 5% off) are marked and left out of pooled tests.

### SPLIT-V (full) (3 seeds)

| budget f | tokens (full) | acc | full acc | gap to full | matched | reuse/coarse/split |
| --- | --- | --- | --- | --- | --- | --- |
| 0.2285 | 367 (367) | 93.22 | 93.22 | +0.00 [+0.00, +0.00] | yes | 0.62/0.19/0.19 |
| 0.2848 | 457 (457) | 94.14 | 94.14 | +0.00 [+0.00, +0.00] | yes | 0.58/0.17/0.25 |
| 0.3698 | 593 (593) | 94.58 | 94.58 | +0.00 [+0.00, +0.00] | yes | 0.52/0.13/0.34 |
| 0.5093 | 815 (815) | 95.12 | 95.12 | +0.00 [+0.00, +0.00] | yes | 0.43/0.06/0.50 |
| 0.6291 | 1006 (1006) | 95.41 | 95.41 | +0.00 [+0.00, +0.00] | yes | 0.35/0.01/0.64 |
| 0.7358 | 1173 (1173) | 95.37 | 95.37 | +0.00 [+0.00, +0.00] | yes | 0.25/0.00/0.75 |
| 0.8277 | 1310 (1310) | 95.36 | 95.36 | +0.00 [+0.00, +0.00] | yes | 0.16/0.00/0.84 |

- pooled vs RLT (7 matched budgets): +0.46 [+0.24, +0.71]
- pooled vs per-frame SPLIT (nearest RLT-matched budget, 971 vs 968 tokens): +0.32 [+0.07, +0.57]

### w/o reuse (3 seeds)

| budget f | tokens (full) | acc | full acc | gap to full | matched | reuse/coarse/split |
| --- | --- | --- | --- | --- | --- | --- |
| 0.2285 | 392 (367) | 90.91 | 93.22 | -2.32 [-3.11, -1.57] | NO | 0.00/1.00/0.00 |
| 0.2848 | 449 (457) | 92.50 | 94.14 | -1.64 [-2.17, -1.14] | yes | 0.00/0.95/0.05 |
| 0.3698 | 585 (593) | 94.04 | 94.58 | -0.54 [-0.96, -0.11] | yes | 0.00/0.84/0.16 |
| 0.5093 | 809 (815) | 94.97 | 95.12 | -0.15 [-0.47, +0.17] | yes | 0.00/0.65/0.35 |
| 0.6291 | 998 (1006) | 95.29 | 95.41 | -0.12 [-0.38, +0.12] | yes | 0.00/0.48/0.52 |
| 0.7358 | 1160 (1173) | 95.32 | 95.37 | -0.04 [-0.27, +0.17] | yes | 0.00/0.35/0.65 |
| 0.8277 | 1298 (1310) | 95.25 | 95.36 | -0.11 [-0.28, +0.06] | yes | 0.00/0.23/0.77 |

- pooled vs full SPLIT-V: -0.43 [-0.65, -0.22]; per seed -0.41, -0.41, -0.48
- pooled vs RLT (6 matched budgets): -0.17 [-0.45, +0.10]
- pooled vs per-frame SPLIT (nearest RLT-matched budget, 962 vs 968 tokens): +0.10 [-0.12, +0.29]

### w/o memory (3 seeds)

| budget f | tokens (full) | acc | full acc | gap to full | matched | reuse/coarse/split |
| --- | --- | --- | --- | --- | --- | --- |
| 0.2285 | 363 (367) | 93.08 | 93.22 | -0.14 [-0.55, +0.27] | yes | 0.60/0.23/0.18 |
| 0.2848 | 453 (457) | 93.98 | 94.14 | -0.16 [-0.52, +0.18] | yes | 0.55/0.21/0.24 |
| 0.3698 | 587 (593) | 94.70 | 94.58 | +0.12 [-0.17, +0.42] | yes | 0.49/0.18/0.33 |
| 0.5093 | 808 (815) | 95.09 | 95.12 | -0.03 [-0.26, +0.22] | yes | 0.40/0.11/0.49 |
| 0.6291 | 997 (1006) | 95.13 | 95.41 | -0.28 [-0.51, -0.07] | yes | 0.32/0.06/0.62 |
| 0.7358 | 1166 (1173) | 95.35 | 95.37 | -0.02 [-0.20, +0.17] | yes | 0.24/0.02/0.74 |
| 0.8277 | 1311 (1310) | 95.24 | 95.36 | -0.11 [-0.27, +0.04] | yes | 0.16/0.00/0.84 |

- pooled vs full SPLIT-V: -0.09 [-0.24, +0.06]; per seed +0.07, -0.19, -0.15
- pooled vs RLT (7 matched budgets): +0.38 [+0.15, +0.62]
- pooled vs per-frame SPLIT (nearest RLT-matched budget, 967 vs 968 tokens): +0.28 [+0.02, +0.52]

### w/o warm-start (RL only) (3 seeds)

| budget f | tokens (full) | acc | full acc | gap to full | matched | reuse/coarse/split |
| --- | --- | --- | --- | --- | --- | --- |
| 0.2285 | 365 (367) | 93.14 | 93.22 | -0.08 [-0.48, +0.32] | yes | 0.71/0.07/0.21 |
| 0.2848 | 455 (457) | 93.79 | 94.14 | -0.35 [-0.71, -0.02] | yes | 0.66/0.07/0.27 |
| 0.3698 | 589 (593) | 94.49 | 94.58 | -0.09 [-0.39, +0.20] | yes | 0.61/0.02/0.37 |
| 0.5093 | 811 (815) | 95.14 | 95.12 | +0.02 [-0.20, +0.24] | yes | 0.45/0.04/0.51 |
| 0.6291 | 995 (1006) | 95.32 | 95.41 | -0.09 [-0.26, +0.08] | yes | 0.27/0.12/0.60 |
| 0.7358 | 1159 (1173) | 95.35 | 95.37 | -0.02 [-0.19, +0.15] | yes | 0.17/0.12/0.71 |
| 0.8277 | 1300 (1310) | 95.29 | 95.36 | -0.06 [-0.22, +0.09] | yes | 0.11/0.08/0.81 |

- pooled vs full SPLIT-V: -0.10 [-0.24, +0.05]; per seed -0.08, -0.15, -0.06
- pooled vs RLT (7 matched budgets): +0.37 [+0.15, +0.61]
- pooled vs per-frame SPLIT (nearest RLT-matched budget, 963 vs 968 tokens): +0.27 [+0.01, +0.52]

### w/o RL (warm-start only) (3 seeds)

| budget f | tokens (full) | acc | full acc | gap to full | matched | reuse/coarse/split |
| --- | --- | --- | --- | --- | --- | --- |
| 0.2285 | 371 (367) | 92.40 | 93.22 | -0.83 [-1.36, -0.25] | yes | 0.35/0.55/0.10 |
| 0.2848 | 460 (457) | 93.44 | 94.14 | -0.70 [-1.20, -0.23] | yes | 0.34/0.48/0.17 |
| 0.3698 | 594 (593) | 94.29 | 94.58 | -0.29 [-0.69, +0.11] | yes | 0.33/0.38/0.28 |
| 0.5093 | 814 (815) | 95.17 | 95.12 | +0.05 [-0.21, +0.33] | yes | 0.31/0.23/0.46 |
| 0.6291 | 1012 (1006) | 95.37 | 95.41 | -0.04 [-0.28, +0.19] | yes | 0.27/0.11/0.62 |
| 0.7358 | 1183 (1173) | 95.41 | 95.37 | +0.04 [-0.15, +0.26] | yes | 0.22/0.03/0.75 |
| 0.8277 | 1323 (1310) | 95.40 | 95.36 | +0.04 [-0.14, +0.23] | yes | 0.15/0.00/0.84 |

- pooled vs full SPLIT-V: -0.25 [-0.44, -0.04]; per seed -0.27, -0.22, -0.25
- pooled vs RLT (7 matched budgets): +0.22 [-0.06, +0.51]
- pooled vs per-frame SPLIT (nearest RLT-matched budget, 978 vs 968 tokens): +0.26 [+0.00, +0.52]

### label reward, RL only (1 seed)

| budget f | tokens (full) | acc | full acc | gap to full | matched | reuse/coarse/split |
| --- | --- | --- | --- | --- | --- | --- |
| 0.2285 | 361 (367) | 92.07 | 93.22 | -1.15 [-1.83, -0.51] | yes | 0.53/0.32/0.15 |
| 0.2848 | 453 (457) | 93.63 | 94.14 | -0.51 [-1.07, +0.04] | yes | 0.56/0.21/0.24 |
| 0.3698 | 589 (593) | 94.18 | 94.58 | -0.40 [-0.91, +0.08] | yes | 0.62/0.00/0.38 |
| 0.5093 | 810 (815) | 94.90 | 95.12 | -0.22 [-0.61, +0.14] | yes | 0.48/0.00/0.52 |
| 0.6291 | 995 (1006) | 95.08 | 95.41 | -0.33 [-0.68, +0.03] | yes | 0.37/0.00/0.63 |
| 0.7358 | 1160 (1173) | 95.24 | 95.37 | -0.12 [-0.40, +0.14] | yes | 0.26/0.00/0.74 |
| 0.8277 | 1302 (1310) | 95.27 | 95.36 | -0.09 [-0.33, +0.14] | yes | 0.17/0.00/0.83 |

- pooled vs full SPLIT-V: -0.40 [-0.66, -0.15]; per seed -0.40
- pooled vs RLT (7 matched budgets): +0.06 [-0.24, +0.36]
- pooled vs per-frame SPLIT (nearest RLT-matched budget, 964 vs 968 tokens): +0.09 [-0.23, +0.39]

## Budget conditioning (H4)

| budget | RLT (interp.) | trained at target | rho 0.4 + mu (seed mean; seed 0) | conditioned | cond - target | rho0.4 seed 0 - target | rho0.4 3 seeds - target |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 25% | 92.01 | 93.60 (400 tok) | 93.72 (402 tok); 93.34 | 93.50 (402 tok) | -0.11 [-0.74, +0.50] | -0.26 [-0.87, +0.37] | +0.11 [-0.41, +0.66] |
| 40% | 94.37 | 94.63 (644 tok) | 94.53 (640 tok); 94.63 | 94.58 (642 tok) | -0.05 [-0.50, +0.40] | -- | -- |
| 60% | 95.27 | 95.37 (950 tok) | 95.35 (959 tok); 95.45 | 95.16 (962 tok) | -0.21 [-0.58, +0.13] | +0.08 [-0.26, +0.42] | -0.03 [-0.32, +0.26] |

Cross table (accuracy, tokens): rows = policy, columns = budget

| policy | 25% | 40% | 60% |
| --- | --- | --- | --- |
| splitv_rho0.25_kl | 93.60 (400) | 94.61 (646) | 95.19 (953) |
| splitv_rho0.4_kl | 93.34 (401) | 94.63 (644) | 95.45 (964) |
| splitv_rho0.6_kl | 93.13 (406) | 94.69 (649) | 95.37 (950) |
| splitv_cond_kl | 93.50 (402) | 94.58 (642) | 95.16 (962) |

## Per class (H3)

SPLIT-V at budget f = 0.3698 (593 tokens) vs RLT tau 0.4; 101 classes; static = share of fine tubelets RLT drops at tau 0.1 (class mean over test clips); Spearman with a bootstrap over classes; gaps are paired bootstraps over the clips of each third.

- reuse share vs static: +0.96 [+0.94, +0.98]
- split share of re-encoded regions vs static: +0.82 [+0.74, +0.87]

| third of classes | clips | gap to RLT, all budgets | tokens SPLIT-V / RLT | gap to RLT, 3 lowest | tokens |
| --- | --- | --- | --- | --- | --- |
| most moving | 1274 | -0.14 [-0.46, +0.18] | 890 / 1025 | -0.04 [-0.65, +0.56] | 522 / 639 |
| middle | 1213 | +0.68 [+0.23, +1.13] | 825 / 833 | +1.44 [+0.49, +2.36] | 476 / 465 |
| most static | 1296 | +0.85 [+0.43, +1.30] | 739 / 644 | +1.65 [+0.82, +2.55] | 421 / 347 |

- cost of removing reuse, most moving third (1274 clips): +0.31 [-0.01, +0.65]
- cost of removing reuse, middle third (1213 clips): +0.92 [+0.55, +1.30]
- cost of removing reuse, most static third (1296 clips): +0.10 [-0.28, +0.48]
- most static minus most moving: -0.21 [-0.71, +0.28]
- over the two lowest matched budgets (f = 0.2848, 0.3698):
  - most moving: +0.81 [+0.17, +1.47]
  - middle: +1.47 [+0.74, +2.25]
  - most static: +1.00 [+0.22, +1.79]
- per budget (points, full minus no-reuse):
  - most moving: f 0.2848: +1.07, f 0.3698: +0.55, f 0.5093: +0.00, f 0.6291: +0.16, f 0.7358: +0.05, f 0.8277: +0.03
  - middle: f 0.2848: +1.98, f 0.3698: +0.96, f 0.5093: +0.85, f 0.6291: +0.77, f 0.7358: +0.49, f 0.8277: +0.44
  - most static: f 0.2848: +1.88, f 0.3698: +0.13, f 0.5093: -0.36, f 0.6291: -0.51, f 0.7358: -0.39, f 0.8277: -0.13

Most static classes: PlayingPiano (68% static, reuse 70%), WritingOnBoard (68% static, reuse 67%), TableTennisShot (66% static, reuse 66%), WallPushups (64% static, reuse 66%), Typing (60% static, reuse 64%)
Least static classes: Swing (5% static, reuse 39%), Punch (9% static, reuse 40%), Rafting (10% static, reuse 42%), HorseRiding (10% static, reuse 43%), Kayaking (11% static, reuse 44%)
