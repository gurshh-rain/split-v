*This was trained on an M5 Macbook Pro, currently running far more tests on a 5070 + larger datasets.
# Paper figures

Figures for the SPLIT-V paper, made from saved evaluation outputs. Nothing here retrains or re-evaluates a model.

```bash
python figures/make_figures.py      # Figures 1-5 and numbers.md, from runs/phase2_ucf101/eval_phase4_{seeds,perframe}.*
python figures/qualitative.py       # Figure 6; runs the backbone and one policy on two test clips (CPU, ~5 s)
```

Inputs, all in `runs/phase2_ucf101/`:
- `eval_phase4_seeds.json` and `_per_clip.npz`: every method on the 3,783 UCF101 split-1 test clips, with SPLIT-V
  calibrated to RLT's budgets.
- `eval_phase4_perframe.json` and `_per_clip.npz`: SPLIT-V calibrated to per-frame SPLIT's budgets.
- The checkpoint `splitv_rho0.4_kl.pt` (Figure 6).

The README's Phase 4 section has the commands that produce them. `numbers.md` is regenerated with the figures and
lists every number they show; use it for captions and the text.

Style:
- Each figure is written as a vector PDF (fonts embedded, Type 42) and a 300 dpi PNG preview.
- Arial 7-8 pt. Widths are 3.25 in (one column) or 6.875 in (two columns).
- Colours follow the entity in every figure: SPLIT-V blue, RLT orange, per-frame SPLIT aqua and the entropy split gray.
  The training variants in Figure 5 are yellow and pink. The palette passed a colour-vision-deficiency check.
- Orange, aqua, yellow and pink are below 3:1 contrast on white, so every series is also named in a legend, and
  figures with several series also use different marker shapes.

## Figure 1: `fig1_tradeoff` (two columns)

Accuracy against tokens per clip (left) and GFLOPs per clip (right). SPLIT-V is the mean of 3 seeds, with the shaded
band showing the range over seeds. Its GFLOPs include the 1.7 GFLOPs the policy spends choosing tokens.

> **Figure 1. Accuracy–cost trade-off on UCF101.** Top-1 accuracy on the 3,783 split-1 test clips against tokens per
> clip (left) and GFLOPs per clip, selection included (right). SPLIT-V is the mean of three training seeds (shaded:
> range over seeds); its cost knob μ is calibrated on training clips to RLT's token counts. The dashed line is the
> backbone with all 1,568 tokens (95.35%). SPLIT-V is above RLT at low budgets (93.22% vs 91.57% at about 370
> tokens) and level with it once accuracy saturates.

## Figure 2: `fig2_paired_gaps` (two columns)

The paired accuracy gap between SPLIT-V and each baseline, at each of the baseline's budgets.
- **Point:** the gap with per-clip correctness averaged over the 3 seeds.
- **Bar:** 95% CI from a paired bootstrap over clips.
- **Filled:** the CI excludes 0.
- **Gray ticks:** the gap for each seed.

> **Figure 2. Paired accuracy gaps at matched token budgets.** Left: SPLIT-V minus RLT at each RLT threshold
> (τ = 0.8 … 0.025), with SPLIT-V calibrated on training clips to RLT's mean token count; on test clips SPLIT-V uses
> 1–3% fewer tokens. Right: SPLIT-V minus per-frame SPLIT at each of its fixed budgets, with SPLIT-V calibrated
> on training clips to that budget. On test clips SPLIT-V uses 0.4–2.2% more
> tokens than per-frame SPLIT, worth at most about 0.05 points. Points average per-clip correctness over three seeds; bars are
> 95% paired-bootstrap CIs over the 3,783 test clips; filled points exclude zero; gray ticks are individual seeds.

## Figure 3: `fig3_ablations` (two columns)

A forest plot of curve-level gaps. For each comparison, per-clip correctness is averaged over the seeds and the
7 budgets, and a paired bootstrap over clips gives the 95% CI. Filled points exclude 0.

> **Figure 3. Where the gain comes from.** Accuracy gaps averaged over the seven matched budgets, with 95%
> paired-bootstrap CIs over test clips (three seeds averaged unless marked). SPLIT-V beats RLT by +0.46 and
> per-frame SPLIT by +0.33. PPO adds +0.25 points over the same
> policy trained by imitation only; RL alone, from a random policy, beats RLT (+0.37), while imitation alone does not
> (+0.22, CI includes 0). The distillation reward beats the label reward by +0.31 when RL starts from scratch. The
> learned placement beats the same actions at random positions by +0.71 (seed 0).

## Figure 4: `fig4_actions` (two columns)

The share of the 392 region-slots per clip that are reused or dropped (0 tokens), kept coarse (1 token) or split
(4 tokens), at each budget, as a 3-seed mean. RLT has no coarse action.

> **Figure 4. How SPLIT-V spends its budget.** Share of region-slots that are reused (no new token), kept coarse
> (one 32-px token) or split (four 16-px tokens), at each matched budget. RLT can only keep or drop fine tokens.
> At low budgets SPLIT-V uses the coarse action for up to 19% of regions, instead of splitting or dropping them;
> at high budgets it behaves like RLT, reusing less and splitting more.

## Figure 5: `fig5_variants` (one column)

The gap to RLT at each RLT budget for each training variant, as seed means. The warm-start heuristic is shown only
where its token count is within 10% of RLT's, because it cannot spend more than about 1,000 tokens.

> **Figure 5. Learning matters most at low budgets.** Accuracy minus RLT at RLT's budgets for SPLIT-V (warm-start +
> PPO), RL only (no warm-start), warm-start only (imitation, no PPO) and the heuristic that the warm-start imitates
> (three seeds each; the heuristic is deterministic). At 30% of the tokens PPO lifts the gap from +0.36 (imitation)
> to +1.07; RL from scratch reaches +0.71. Above half the tokens all variants are within 0.21 points of RLT, which is
> itself within 0.35 points of the all-token accuracy.

## Figure 6: `fig6_qualitative` (two columns)

Two test clips that both methods classify correctly: the clip where SPLIT-V reuses the most and the clip where it
reuses the least. SPLIT-V is at the budget matched to RLT at τ = 0.4.
- **Faded:** no new token; earlier tokens stand in.
- **Yellow square:** one coarse 32-px token.
- **White grid:** four fine 16-px tokens.

> **Figure 6. Token placement on two test clips.** Each column is one of the 8 time slots (2 frames each). Faded
> regions carry no new token (the earlier token is reused); yellow squares are single coarse tokens; white grids are
> fine tokens. Top: a nearly static clip (PlayingPiano). Both methods reuse almost everything after slot 1, but
> SPLIT-V encodes slot 1 mostly with coarse tokens and later re-encodes only regions around the keyboard: 141 tokens
> against RLT's 197. Bottom: a clip with large camera and subject motion (PoleVault). SPLIT-V codes the plain sky
> in slot 1 coarsely and reuses or coarsens much of the last slots, which RLT keeps at full resolution: 863 tokens
> against 1,196.
