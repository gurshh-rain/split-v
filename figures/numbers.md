# Numbers behind the figures (eval tag phase4_seeds, 3783 test clips)

seeds: main ['splitv_rho0.4_kl', 'splitv_rho0.4_kl_s1', 'splitv_rho0.4_kl_s2'], RL only ['splitv_rho0.4_kl_scratch', 'splitv_rho0.4_kl_scratch_s1', 'splitv_rho0.4_kl_scratch_s2'], warm-start only ['splitv_rho0.4_kl_wsonly', 'splitv_rho0.4_kl_wsonly_s1', 'splitv_rho0.4_kl_wsonly_s2']

## SPLIT-V curve (seed mean)

| budget | tokens | GFLOPs | acc | min-max over seeds |
| --- | --- | --- | --- | --- |
| 0.2285 | 367 | 22.8 | 93.22 | 93.05-93.44 |
| 0.2848 | 457 | 28.0 | 94.14 | 93.92-94.32 |
| 0.3698 | 593 | 36.6 | 94.58 | 94.53-94.63 |
| 0.5093 | 815 | 51.9 | 95.12 | 94.95-95.35 |
| 0.6291 | 1006 | 66.7 | 95.41 | 95.19-95.61 |
| 0.7358 | 1173 | 80.4 | 95.37 | 95.35-95.37 |
| 0.8277 | 1310 | 92.2 | 95.36 | 95.32-95.43 |

## SPLIT-V curve at per-frame SPLIT's budgets (seed mean, eval tag phase4_perframe)

| budget | tokens | GFLOPs | acc | min-max over seeds |
| --- | --- | --- | --- | --- |
| 0.3418 | 548 | 33.7 | 94.51 | 94.42-94.61 |
| 0.4337 | 694 | 43.3 | 94.70 | 94.53-95.00 |
| 0.5255 | 840 | 53.8 | 95.23 | 95.06-95.43 |
| 0.6173 | 987 | 65.2 | 95.36 | 95.19-95.48 |
| 0.7092 | 1132 | 77.0 | 95.34 | 95.29-95.40 |
| 0.801 | 1270 | 88.7 | 95.34 | 95.27-95.43 |
| 0.8929 | 1406 | 100.9 | 95.35 | 95.27-95.43 |

## SPLIT-V − RLT

| baseline | its tokens | SPLIT-V tokens | gap [95% CI] | per seed |
| --- | --- | --- | --- | --- |
| rlt@tau0.8 | 372 | 367 | +1.66 [+0.99, +2.36] | +1.48, +1.61, +1.88 |
| rlt@tau0.6 | 468 | 457 | +1.07 [+0.54, +1.67] | +0.85, +1.24, +1.11 |
| rlt@tau0.4 | 610 | 593 | +0.32 [-0.14, +0.80] | +0.32, +0.26, +0.37 |
| rlt@tau0.2 | 838 | 815 | +0.11 [-0.22, +0.48] | +0.34, +0.05, -0.05 |
| rlt@tau0.1 | 1029 | 1006 | -0.04 [-0.31, +0.21] | +0.16, -0.03, -0.26 |
| rlt@tau0.05 | 1190 | 1173 | -0.04 [-0.26, +0.18] | -0.03, -0.03, -0.05 |
| rlt@tau0.025 | 1326 | 1310 | +0.17 [-0.04, +0.39] | +0.13, +0.13, +0.24 |

## SPLIT-V − per-frame SPLIT (eval tag phase4_perframe: SPLIT-V calibrated to per-frame SPLIT's budgets on training clips)

| baseline | its tokens | SPLIT-V tokens | gap [95% CI] | per seed |
| --- | --- | --- | --- | --- |
| vpolicy_rho0.4_f1@k6 | 536 | 548 | +0.64 [+0.10, +1.23] | +0.56, +0.63, +0.74 |
| vpolicy_rho0.4_f1@k12 | 680 | 694 | +0.26 [-0.23, +0.76] | +0.56, +0.08, +0.13 |
| vpolicy_rho0.4_f1@k18 | 824 | 840 | +0.52 [+0.08, +0.95] | +0.71, +0.50, +0.34 |
| vpolicy_rho0.4_f1@k24 | 968 | 987 | +0.62 [+0.21, +1.00] | +0.74, +0.66, +0.45 |
| vpolicy_rho0.4_f1@k30 | 1112 | 1132 | +0.28 [-0.06, +0.61] | +0.34, +0.24, +0.26 |
| vpolicy_rho0.4_f1@k36 | 1256 | 1270 | +0.04 [-0.25, +0.33] | -0.03, +0.03, +0.13 |
| vpolicy_rho0.4_f1@k42 | 1400 | 1406 | -0.03 [-0.29, +0.25] | -0.11, -0.03, +0.05 |

## Pooled gaps (Figure 3)

| group | comparison | gap [95% CI] | budgets | seeds |
| --- | --- | --- | --- | --- |
| SPLIT-V vs baselines | vs RLT | +0.46 [+0.24, +0.71] | 7 | 3 |
| SPLIT-V vs baselines | vs per-frame SPLIT | +0.33 [+0.08, +0.58] | 7 | 3 |
| What learning adds | vs warm-start only (no PPO) | +0.25 [+0.04, +0.44] | 7 | 3 |
| What learning adds | vs same actions at random places (1 seed) | +0.71 [+0.42, +1.00] | 7 | 1 |
| RL alone (no warm-start) | vs RLT | +0.37 [+0.15, +0.61] | 7 | 3 |
| RL alone (no warm-start) | vs per-frame SPLIT | +0.33 [+0.07, +0.57] | 7 | 3 |
| Imitation alone (no RL) | vs RLT | +0.22 [-0.06, +0.51] | 7 | 3 |
| Reward (RL alone) | distillation vs label reward (label: 1 seed) | +0.31 [+0.09, +0.55] | 7 | 3 |

## Gap to RLT per budget, by training variant (Figure 5; seed means, points)

| RLT budget | SPLIT-V | RL only | warm-start only | heuristic (its tokens) |
| --- | --- | --- | --- | --- |
| rlt@tau0.8 (372) | +1.66 | +1.58 | +0.83 | +0.85 (359) |
| rlt@tau0.6 (468) | +1.07 | +0.71 | +0.36 | +0.16 (440) |
| rlt@tau0.4 (610) | +0.32 | +0.23 | +0.03 | +0.29 (561) |
| rlt@tau0.2 (838) | +0.11 | +0.13 | +0.17 | +0.19 (862) |
| rlt@tau0.1 (1029) | -0.04 | -0.13 | -0.09 | -0.05 (1007) |
| rlt@tau0.05 (1190) | -0.04 | -0.05 | +0.01 | cannot reach this budget |
| rlt@tau0.025 (1326) | +0.17 | +0.11 | +0.21 | cannot reach this budget |
