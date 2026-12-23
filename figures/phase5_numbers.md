# Phase 5, part A: camera motion (H2), from eval_phase6_ablation and camera_motion.npz

Camera motion = median over the clip's frame pairs of the mean displacement of a robust global affine fit, px of the 224 crop per frame step (4 raw frames). Thirds at the terciles of 1000 training videos: still <= 0.30, moving >= 3.19 px/step. Gaps are paired bootstraps over the clips of each group (seed means of three seeds).

| group | clips | median motion | explained by global fit | RLT static share (tau 0.1) | all-token acc |
| --- | --- | --- | --- | --- | --- |
| still | 1191 | 0.02 | -0.00 | 0.58 | 95.63 |
| middle | 1364 | 1.20 | 0.17 | 0.30 | 95.23 |
| moving | 1228 | 7.00 | 0.28 | 0.16 | 95.20 |

At the budget matched to RLT tau 0.4 (f = 0.3698):

| group | tokens SPLIT-V / RLT | SPLIT-V reuse / coarse / split |
| --- | --- | --- |
| still | 500 / 369 | 0.63 / 0.07 / 0.30 |
| middle | 624 / 592 | 0.50 / 0.13 / 0.37 |
| moving | 650 / 863 | 0.44 / 0.20 / 0.37 |

| group | gap to RLT, 7 budgets | tokens | gap to RLT, 3 lowest | tokens | gap to per-frame SPLIT |
| --- | --- | --- | --- | --- | --- |
| still | +1.06 [+0.57, +1.59] | 697 / 577 | +2.01 [+0.99, +3.04] | 396 / 312 | +0.32 [-0.21, +0.87] |
| middle | +0.42 [+0.04, +0.81] | 853 / 855 | +0.95 [+0.18, +1.74] | 493 / 455 | +0.12 [-0.27, +0.50] |
| moving | -0.07 [-0.41, +0.24] | 893 / 1058 | +0.12 [-0.55, +0.71] | 524 / 681 | +0.56 [+0.09, +1.02] |

Accuracy at equal tokens within each group (RLT's curve on the group's clips interpolated at SPLIT-V's token count on the same clips; bootstrap over the group's clips):

- still: all in-range budgets +0.41 [-0.06, +0.85] (budgets [0.2285, 0.2848, 0.3698, 0.5093, 0.6291, 0.7358]); 3 lowest in range +0.82 [+0.05, +1.68]
  - RLT tokens [263, 303, 369, 497, 652, 855, 1097] acc [91.02, 92.19, 92.78, 94.37, 95.55, 95.55, 95.13]
  - SPLIT-V tokens [305, 383, 500, 687, 833, 994, 1180] acc [93.28, 94.15, 94.57, 95.24, 95.61, 95.58, 95.58]
- middle: all in-range budgets +0.24 [-0.14, +0.57] (budgets [0.2285, 0.2848, 0.3698, 0.5093, 0.6291, 0.7358, 0.8277]); 3 lowest in range +0.57 [-0.05, +1.24]
  - RLT tokens [338, 434, 592, 866, 1095, 1269, 1389] acc [92.16, 93.7, 95.45, 95.82, 95.6, 95.38, 95.16]
  - SPLIT-V tokens [378, 475, 624, 868, 1056, 1225, 1347] acc [94.01, 94.77, 95.38, 95.65, 95.6, 95.43, 95.38]
- moving: all in-range budgets +0.16 [-0.14, +0.57] (budgets [0.3698, 0.5093, 0.6291, 0.7358, 0.8277]); 3 lowest in range +0.32 [-0.06, +1.06]
  - RLT tokens [515, 664, 863, 1137, 1321, 1427, 1478] acc [91.45, 93.24, 94.38, 94.71, 95.2, 95.28, 95.28]
  - SPLIT-V tokens [415, 508, 650, 879, 1118, 1289, 1394] acc [92.29, 93.43, 93.7, 94.41, 95.01, 95.09, 95.11]

Tokens in the per-frame SPLIT pairing (SPLIT-V / per-frame): still 839 / 968, middle 1013 / 968, moving 1053 / 968

- moving minus still, gap to RLT over 7 budgets: -1.13 [-1.76, -0.53]
- moving minus still, gap to RLT over the 3 lowest: -1.89 [-3.14, -0.70]
- the same within the static thirds of classes (per-class analysis), 7 budgets: -0.62 [-1.37, +0.14]; 3 lowest: -0.87 [-2.34, +0.65]
- clips per (camera group x class third: moving / middle / static classes): {'still': [84, 371, 736], 'middle': [400, 492, 472], 'moving': [790, 350, 88]}

Cost of removing reuse (full minus no-reuse; budgets [0.2848, 0.3698, 0.5093, 0.6291, 0.7358, 0.8277]; two lowest = first two):

- still: all +0.49 [+0.06, +0.95]; two lowest +1.23 [+0.46, +2.06]
- middle: all +0.50 [+0.23, +0.78]; two lowest +1.26 [+0.62, +1.91]
- moving: all +0.30 [-0.05, +0.64]; two lowest +0.76 [+0.03, +1.48]
- moving minus still (all budgets): -0.20 [-0.76, +0.35]

## Development check on 1,000 training videos: motion-compensated RLT vs RLT (splitv/mc_check.py)

At equal tokens within each camera third (RLT's curve interpolated at compensated RLT's token counts). KL gain = RLT's KL minus compensated RLT's (positive: compensation keeps the prediction closer to the all-token one); agreement gain in points of top-1 agreement with the all-token prediction.

| group | clips | KL gain | agreement gain | taus in range |
| --- | --- | --- | --- | --- |
| still | 334 | +0.0010 [+0.0003, +0.0018] | +0.04 [+0.01, +0.08] | 0.05, 0.1, 0.2, 0.4, 0.6 |
| middle | 332 | +0.0000 [-0.0021, +0.0019] | +0.01 [-0.27, +0.33] | 0.025, 0.05, 0.1, 0.2, 0.4, 0.6 |
| moving | 334 | -0.0001 [-0.0029, +0.0023] | -0.24 [-0.61, +0.02] | 0.05, 0.1, 0.2, 0.4, 0.6, 0.8 |
| all | 1000 | +0.0014 [+0.0001, +0.0027] | -0.06 [-0.21, +0.08] | 0.05, 0.1, 0.2, 0.4, 0.6 |
- still: tokens RLT [1074, 816, 614, 463, 347, 289, 254] / compensated [1075, 815, 605, 452, 341, 286, 252]; KL RLT [0.004, 0.0074, 0.0142, 0.028, 0.0411, 0.065, 0.0924] / compensated [0.004, 0.0074, 0.0141, 0.0288, 0.0413, 0.0661, 0.0929]
- middle: tokens RLT [1392, 1276, 1101, 870, 598, 436, 339] / compensated [1389, 1217, 955, 669, 455, 358, 304]; KL RLT [0.0005, 0.0011, 0.0033, 0.0074, 0.0178, 0.0331, 0.0527] / compensated [0.0005, 0.0016, 0.005, 0.0121, 0.0312, 0.0528, 0.0636]
- moving: tokens RLT [1472, 1423, 1322, 1149, 877, 674, 523] / compensated [1490, 1416, 1266, 1050, 792, 639, 541]; KL RLT [0.0003, 0.0005, 0.0008, 0.0019, 0.0056, 0.0123, 0.024] / compensated [0.0002, 0.0003, 0.0009, 0.0035, 0.0076, 0.0158, 0.0228]
- all: tokens RLT [1312, 1171, 1012, 827, 607, 466, 372] / compensated [1318, 1149, 942, 724, 530, 428, 366]; KL RLT [0.0016, 0.003, 0.0061, 0.0124, 0.0215, 0.0368, 0.0564] / compensated [0.0016, 0.0031, 0.0067, 0.0148, 0.0267, 0.0449, 0.0597]
