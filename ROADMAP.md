# RTX 5070 experiment checklist

Use [the original test plan](plans/5070_test_plan.pdf), [local setup](SETUP.md) and [analysis protocol](EXPERIMENTS.md). A negative scientific result is a valid outcome. Preserve every run and its decision.

| Step | Status | Required evidence or decision |
| --- | --- | --- |
| Environment | Verified | Single RTX 5070, CUDA-enabled build with SM120, BF16, model checks and three datasets. |
| Input preservation | Verified | Original [Mac files](records/m5-inputs.json) and the manuscript remain at their original paths. Backup matches the source. |
| 0 · Reproduction | Passed | [3,783-video gate](runs/rtx5070/stage0/gate.json) passed at 95.268% all-token, 94.211% RLT at 0.4 and +0.488 points for the three-seed mean lead. [Training](runs/rtx5070/stage0/splitv_cuda_test.json) took 11.6 minutes. |
| 1 · Recipe | Passed | [D selected](runs/rtx5070/stage1/decision.json) on the 1,584 held-out clips across all three seeds. Its lead over B is inconclusive. |
| 2 · Policy | Complete, retain base | [No alternative passed](runs/rtx5070/stage2/decision.json) the matched-compute gain of ≥0.3 points with a gain in all three seeds. |
| 3 · Adaptation | Complete, omit adaptation | [All four arms complete](runs/rtx5070/stage3/decision.json). No seed reached ≥0.3 points of additional lead over tuned RLT. [Locked UCF101 evaluation](runs/rtx5070/stage3/final/results.json) gave +0.342 points [+0.117, +0.577] over RLT. |
| 4 · SSv2 | Passed | [One-view check](runs/rtx5070/stage4/pretrained.json) 85.460%. [Pilot](runs/rtx5070/stage4/pilot/results.json) +3.966 and [full fits](runs/rtx5070/stage4/full_dev/results.json) +4.301 on development. [Official validation](runs/rtx5070/stage4/full/results.json) +4.337 points [+4.130, +4.556] across three seeds. The lower bound exceeds zero. Actual token use was 5.19% higher than RLT. |
| HMDB51 · Camera annotations | Complete | [Three official splits × three seeds](runs/rtx5070/hmdb51/results.json). Lead +1.508 points [+1.199, +1.816] overall, +0.884 moving and +2.490 static. Intervals cluster on video identity across splits. |
| 5 · Systems | Complete | [Parity sample passed](runs/rtx5070/stage5/parity.json). [516 trials](runs/rtx5070/stage5/timing_summary.csv) across all three batch sizes. One repeated class change on the larger timing set. No positive SPLIT-V result among the five [near-time comparisons](runs/rtx5070/stage5/time_pairs.csv). |
| Report | Complete | [Standalone study](../SPLIT_V_RTX5070_Results.pdf) with 29 inspected pages, 32 tables and 18 figures. The [run index](../results/jobs.csv), [430 recalculated settings](../results/joint_points.csv), [checkpoint digests](../results/checkpoints.csv) and [checksum manifest](../results/manifest.csv) preserve the evidence. |

## Run order

Start in this folder with the environment from [SETUP.md](SETUP.md). The original evaluation arguments are recorded in [the launch manifest](runs/rtx5070/stage0/stage0-eval.json). Use new output paths on independent repetitions. The following commands require the preceding results. The job recorder rejects duplicate log names. The training series can reuse verified completed checkpoints.

```powershell
& $py -m checks.reproduction
& $py -m checks.series port
& $py -m checks.timing parity
& $py -m checks.smoke_study
& $py -m checks.series development
& $py -m checks.selection recipes
& $py -m checks.series architecture
& $py -m checks.selection architecture
& $py -m checks.adapt_series development
& $py -m checks.adapt_series freeze
& $py -m checks.adapt_series refit
& $py -m checks.adapt_series final
& $py -m checks.ucf_details
& $py -m checks.transfer check
& $py -m checks.timing benchmark
& $py -m checks.timing profile
& $py -m checks.hmdb_series run
& $py -m checks.transfer run
& $py -m checks.export_reference
& $py -m checks.plot_reference reproduction
& $py -m checks.plot_reference training
& $py -m checks.plot_development policies
& $py -m checks.plot_development adaptation
& $py -m checks.plot_reference benchmark
& $py -m checks.plot_reference attention
& $py -m checks.timing_overlap
& $py -m checks.plot_transfer hmdb
& $py -m checks.plot_transfer transfer
& $py -m checks.export_study
```

The SSv2 criterion passed, so the conditional camera-following experiment did not trigger. The [three-dataset selector comparison](EXPERIMENTS.md#five-policy-optimizations-on-the-rtx-5070) is complete. The next validation should match realized token counts, include a fixed-count motion baseline with identical graph scheduling, and verify full-set predictions at deployment batch sizes on independent data. The main risks are the HMDB51 accuracy loss and the SSv2 batch-32 slowdown.
