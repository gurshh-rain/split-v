# SPLIT-V on the RTX 5070

2026-12-30T23:04:39-05:00

| Dataset | Fitted policies | Full evaluations | Repeats saved |
|---|---:|---:|---:|
| UCF101 split 1 | 3/3 | 3/3 | 1,323/1,323 |
| HMDB51 split 1 | 3/3 | 3/3 | 1,323/1,323 |
| HMDB51 split 2 | 3/3 | 3/3 | 1,323/1,323 |
| HMDB51 split 3 | 3/3 | 3/3 | 1,323/1,323 |
| SSv2 validation | 3/3 | 3/3 | 756/756 |

**15/15 full evaluations and 6,048/6,048 primary timing records saved.**

Each repeat includes a direct and a diagnostic pass on the same 448 clips, with two warmup batches per pass. Seven implementations use the same frozen training targets.

Output, timing and load audits are complete. The 112 supplemental trials are recorded separately.

- [Full-set measurements](accuracy.csv)
- [Paired accuracy intervals](paired.csv)
- [Validated timing results](timing.csv)
- [Aggregated comparisons](comparison.csv)
- [Final report](report.md)
- [Study design](design.json)
