"""Evidence from the frozen UCF101 reproduction, development sweeps and refit."""

from __future__ import annotations

from report_pages import Chart, Sheet, estimate, h, lead, load, note, p, rows, signed, small, tab


def environment() -> Sheet:
    return Sheet("01", "Experimental environment", "One desktop GPU and a frozen Mac reference", [
        lead("One GeForce RTX 5070 handled training, inference and profiling. Gurshaan Gill’s original checkpoints and M5 measurements supply the reference [1–3]."),
        tab("Hardware and numerical execution. The driver and runtime report different CUDA versions.", "Component|Measured or recorded configuration", [
            ["GPU", "NVIDIA Blackwell, 48 SMs, compute capability 12.0"],
            ["GPU specification [4]", "6,144 CUDA cores, fifth-generation Tensor Cores, 12 GB GDDR7"],
            ["Memory and power", "12,227 MiB reported, 11,007 MiB initially free, 250 W limit"],
            ["Host", "Intel Core i9-14900F, 24 cores / 32 threads, 32 GiB RAM"],
            ["Operating system", "Windows 11 Home x64, build 26300, WDDM"],
            ["NVIDIA software", "Driver 610.88, driver CUDA 13.3, PyTorch runtime 13.2"],
            ["Framework", "Python 3.12.15, PyTorch 2.14.1+cu132, torchvision 0.29.1+cu132"],
            ["Kernels", "Native sm_120, cuDNN 9.24.0, BF16 autocast"],
            ["Model and data", "Transformers 5.27.1, timm 1.0.32, PyAV 19.1.0"],
            ["Analysis", "NumPy 2.5.5, Matplotlib 3.11.2, Pillow 13.0.0"]]),
        h("What a platform ratio measures"),
        p("The M5 reference ran PyTorch MPS with BF16 on a laptop and used padding. The desktop uses a discrete GPU, a separate host, CUDA libraries and different attention kernels. The archive supplies a single timing run. Missing Mac power, clock, allocator and repeated timing statistics prevent a controlled hardware attribution."),
        p("The original plan suggested Linux or WSL2. Native Windows supported the required Blackwell operations and passed the logit checks. At the installed versions, the public variable-length path and the tested xFormers wheels could not execute this workload. Native PyTorch efficient attention accepted cumulative sequence lengths. Section 8 tests that path."),
        h("Model identity and provenance"),
        p("The local split-V-cuda branch starts at phase02 revision a0ae97a970b5. Each job records its base commit and source digests. All 92 Mac files matched the backup. The first 12 SHA-256 digits identify the original backbone (ba0326aa0c5d), per-frame selector (8ec9af446f29) and SPLIT-V seeds 0–2 (7bee1ca9662c, e74f70f983c4, ac24feb91ada)."),
        note("The companion records retain complete digests, command lines and environments. The study code is an uncommitted working copy. The Mac manuscript and its original results remain separate.") ])


def protocol() -> Sheet:
    return Sheet("01", "Experimental environment", "Which videos and computations count?", [
        lead("Every classifier consumes 16 frames at 224 × 224. A fine token covers two frames and 16 × 16 pixels. The full view contains 1,568 fine tokens in eight temporal slots."),
        tab("Development excludes entire source groups for UCF101. Counts are clips per partition.", "Configuration|Classes|Fit|Development|Evaluation", [
            ["UCF101 development", "101", "7,953", "1,584", "Development only"],
            ["UCF101 refit", "101", "9,537", "—", "3,783 test"],
            ["HMDB51, each of three splits", "51", "3,570", "—", "1,530 test"],
            ["SSv2 pilot", "174", "33,435", "1,740", "Development only"],
            ["SSv2 full", "174", "167,173", "1,740", "24,777 validation"]]),
        p("UCF101 [7] and HMDB51 [9] use stride four where feasible, with uniform placement for short clips. SSv2 [8] samples 16 temporal segments with random training offsets and no horizontal flip, preserving left–right labels. Evaluation takes a single centre view. Calibration uses 512 eligible fitting examples."),
        h("A common encoder, different token decisions"),
        p("VideoMAE ViT-S uses width 384, 12 blocks and six heads of width 64. The cached configuration listed 16 heads. Matching the reference six-head implementation gave a maximum real-clip logit discrepancy of 1.55 × 10⁻⁶ in FP32 on CUDA. Public Kinetics and SSv2 weights were pinned to revisions 1bf2b82c8096 and 55947f6dd36a [5, 6]."),
        p("Run-Length Tokenization (RLT) keeps fine tokens when inter-frame change exceeds τ. Per-frame SPLIT chooses a fixed number of regions to subdivide. SPLIT-V can keep a region coarse, emit its four children, or reuse previous coverage. Reuse adds no new token and extends the earlier token’s run length."),
        h("Fitting and cost accounting"),
        p("The backbone uses three epochs of random masks, batch 4, activation checkpointing and AdamW. Learning rates are 0.00002 for pretrained and 0.0002 for new parameters. Policies use batch 8, one imitation epoch and three epochs of proximal policy optimization (PPO) with four rollouts unless specified. Evaluation uses batch 16. Timing uses batches 1, 8 and 32."),
        note("For N retained tokens and width d, each block costs 24Nd² + 4N²d FLOPs under two operations per multiply–accumulate. Results average this expression over clips and include embeddings, the head and learned selector matrices. Padding, elementwise tests, softmax and memory traffic are outside this arithmetic model. Wall time includes their execution.") ])


def reproduction() -> Sheet:
    g = load("stage0/gate.json")
    points = {d["method"]: d for d in rows("stage0/pooled_points.csv")}
    pairs: list[list[str]] = []
    for a, b in zip(g["cuda"]["curve"], g["m5"]["curve"], strict=True):
        tau = str(a["tau"])
        sv = points["splitv_" + tau]
        pairs.append([tau, f"{a['rlt_tokens']:.1f}", f"{float(sv['tokens']):.1f}",
                      f"{100*(1-float(sv['tokens'])/1568):.1f}", f"{a['rlt_pct']:.2f}", f"{a['policy_pct']:.2f}",
                      signed(a["gap_pp"]["mean"]), signed(b["gap_pp"]["mean"])])
    return Sheet("02", "Reproduction of the M5 study", "All three reproduction checks passed", [
        lead("On 3,783 UCF101 test clips, full-token accuracy was 95.268% vs 95.348% on M5. RLT at τ = 0.4 scored 94.211% vs 94.264%. Both passed the 0.1-point tolerance."),
        small("Original weights. SV is the three-seed SPLIT-V mean. Gaps are SV minus RLT in percentage points (pp).",
              "τ|RLT tokens|SV tokens|SV cut (%)|RLT (%)|SV (%)|RTX gap|M5 gap", pairs),
        Chart("reference_tokens", "Only the two smallest budgets give clear positive intervals on both systems. Achieved token counts differ slightly at the same training target."),
        p("Leads were +0.488 pp [0.255, 0.745] on CUDA and +0.463 [0.237, 0.713] on M5. The shift was +0.025 [−0.034, +0.084]. The local tolerance was ±0.10 pp around +0.46, set before scoring."),
        note("Seed leads were +0.457, +0.514 and +0.495 pp on CUDA and +0.464, +0.464 and +0.461 on M5. Correctness changed on three full-token and eight RLT (τ = 0.4) examples.") ])


def arithmetic() -> Sheet:
    return Sheet("02", "Reproduction of the M5 study", "Token savings and arithmetic can disagree", [
        lead("At τ = 0.8, SPLIT-V retained 367.1 tokens versus 371.8 for RLT. The learned selector brought total arithmetic to 22.86 GFLOPs versus 21.77 for RLT."),
        Chart("reference_compute", "Each step marks the highest observed accuracy within a cost limit. Some heuristics are competitive. The frontier omits padding and launch overhead."),
        p("At 536 tokens, random splitting scored 92.995%, entropy splitting 93.365% and per-frame SPLIT 93.894%. RLT plus entropy (τ = 0.1, k = 12) reached 94.449% at 554.5 tokens. Averaging SPLIT-V seeds condenses 81 measurements per platform to 67 settings."),
        Chart("reference_training", "A seed-0 KL policy fit took 11.6 script minutes on the RTX and 27.9 on the M5. This 2.41× ratio corresponds to a 58.4% reduction in elapsed training time. Each system contributed one timed fit."),
        note("The RTX training process took 704.05 seconds including setup, with 1.05 GiB peak allocated and 1.68 GiB reserved. Device activity averaged 57.3%, power 122.4 W and temperature peaked at 71 °C. The Mac used one worker and a test monitor. CUDA used eight workers and a training monitor. These differences limit attribution.") ])


def training_rows(stage: int, methods: list[str], contrast: str) -> list[list[str]]:
    source = rows(f"stage{stage}/development_summary.csv")
    by_seed = {(r["method"], r["seed"]):r for r in source}
    output: list[list[str]] = []
    for method in methods:
        d = by_seed[method, "mean"]
        delta = [signed(float(by_seed[method,str(s)][f"vs_{contrast}_mean_pp"])) for s in range(3)]
        bounds = [float(d[f"vs_{contrast}_{key}_pp"]) for key in ("mean","lo","hi")]
        output.append([method, f"{float(d['top1_pct']):.3f}", *delta, estimate(dict(zip(("mean","lo","hi"),bounds,strict=True)))])
    return output


def development() -> Sheet:
    return Sheet("03", "Clean UCF101 development set", "Recipe D ranks first by a narrow margin", [
        lead("Holding out training groups 23–25 preserved the original ranking at the top. D beat B by only 0.054 pp [−0.144, +0.250]. Seed 1 preferred B."),
        p("A fresh backbone trained for 5,964 updates on the remaining 7,953 clips in 6.8 minutes. The held-out 1,584 clips cover all 101 classes. Full-token top-1 was 97.159%. RLT averaged 96.095% across seven thresholds. Per-frame SPLIT averaged 95.629% at its nearest feasible settings."),
        tab("Seven-budget means. The three seed columns give paired differences from RLT in pp.", "Recipe|Top-1 (%)|Seed 0|Seed 1|Seed 2|Mean gap [95% CI]", training_rows(1,["A","B","D"],"rlt")),
        Chart("dev_recipes", "Held-out contrasts with paired bootstrap intervals. Reducing the entropy coefficient improved the CE recipe on average. D changed both the reward and the imitation threshold, so the difference from B cannot be assigned to KL alone."),
        p("A and B used cross-entropy (CE), warm-start τ = 0.1 and entropy coefficients 0.01 and 0.001 respectively. D used Kullback–Leibler (KL) divergence at temperature 2, warm-start τ = 0.2 and coefficient 0.001. All targeted 40% retention. Each inference price was calibrated independently for its budget."),
        note("The largest fitting residual was 0.082 tokens per clip. Selection used mean performance, so D advanced. The overlap with B limits claims of superiority. The per-frame floor is 392 tokens, above the smallest target.") ])


def architecture() -> Sheet:
    a = rows("stage2/development_summary.csv")
    base = [r for r in a if r["seed"] == "mean" and r["method"] != "rlt"]
    costs = [[r["method"], f"{int(r['policy_params']):,}", f"{float(r['tokens']):.1f}", f"{float(r['selection_gflops']):.3f}",
              f"{float(r['dev_gflops']):.3f}", f"{float(r['policy_minutes']):.2f}"] for r in base]
    return Sheet("04", "Policy architecture experiments", "More rollouts helped two of three seeds", [
        lead("Eight rollouts produced the largest mean change, +0.153 pp. Its interval crosses zero, and the result misses the required +0.3 pp mean with gains in all three seeds."),
        tab("Training-calibrated compute comparisons. The original policy scored 96.356%.", "Change|Top-1 (%)|Seed 0|Seed 1|Seed 2|Gain over base [95% CI]", training_rows(2,["wide","feat4","roll8"],"base")),
        Chart("dev_architecture", "Individual seeds disagree about the change from greater width, deeper features and extra rollouts. The four-block selector consumes part of the fixed budget and leaves fewer tokens for the main encoder."),
        small("Realized development costs. Selection and total are GFLOPs per clip. Training time averages the three script durations per policy.", "Policy|Parameters|Tokens|Selection|Total|Fit (min)",costs),
        note("Width doubled from 128 to 256, depth rose from one to four blocks and rollouts doubled to eight in separate tests. Maximum fitting residual was 0.01169 GFLOPs. Development costs differed from RLT’s 52.631. Retaining the base policy does not establish equivalence.") ])


def adaptation() -> Sheet:
    return Sheet("05", "Backbone optimization", "Tuning did not widen the lead over RLT", [
        lead("After one additional epoch, SPLIT-V improved by 0.195 pp and RLT by 0.231. Their difference in gains was −0.036 pp [−0.337, +0.277]. No seed gained the required 0.3 pp."),
        tab("Development accuracy after adaptation and paired change from each starting model. The random arm uses SPLIT-V as its starting comparison.", "Masks|Top-1 (%)|Seed 0|Seed 1|Seed 2|Change [95% CI]", training_rows(3,["splitv","rlt","perframe","random"],"before")),
        Chart("dev_adaptation", "The lead over equally tuned RLT moved from +0.358 to +0.322 pp. The dashed line marks the adoption threshold. Change by seed was −0.180, −0.063 and +0.135 pp. The shuffled control performed worse."),
        p("Each of the 12 copies took 1,988 optimizer steps using common budget draws within a seed. Embedding modules and the first block stayed frozen. The learned selectors were retrained on their own backbones. The unadapted model supplied the KL targets."),
        p("Shuffling within a clip preserves action counts and keeps the first slot valid. SPLIT-V on its own adapted backbone beat this control by +0.520 pp [+0.216, +0.830]. The advantage over random placement did not extend to equally tuned RLT."),
        note("The decision record locked the unadapted D policy with one feature block, width 128 and four rollouts. The test-set scores on the next page were unavailable to this decision.") ])


def refit() -> Sheet:
    d = load("stage3/final/details.json")
    entries = [[str(r["tau"]), f"{r['rlt']['tokens']['mean']:.1f}", f"{r['splitv']['tokens']['mean']:.1f}",
                f"{r['rlt']['top1_pct']['mean']:.2f}", f"{r['splitv']['top1_pct']['mean']:.2f}",
                f"{r['perframe']['top1_pct']['mean']:.2f}", estimate(r['vs_rlt']['gap_pp'])] for r in d["curve"]]
    return Sheet("05", "Final UCF101 evaluation", "The locked refit retains a modest advantage", [
        lead("SPLIT-V reached 94.674% across the seven budgets against RLT’s 94.332%. The paired lead was +0.342 pp [0.117, 0.577], a relative accuracy gain of 0.36%."),
        p("The final backbone used all 9,537 training clips and one shared initialization, seed 0. Each learned policy was fitted independently for seeds 0, 1 and 2. The 512 training calibration IDs, policy prices, weights and their hashes were locked before one joint evaluation on the 3,783 test videos. Full-token accuracy reached 95.533%."),
        small("Achieved tokens and top-1 accuracy (%) by training-calibrated target. PF is per-frame SPLIT. The interval is the paired SV minus RLT difference in percentage points.", "τ|RLT tok.|SV tok.|RLT|SV|PF|Gap [95% CI]",entries),
        h("Where the gain comes from"),
        p("The largest gain, +1.383 pp, occurred at the tightest target. Average token counts were 811.1 for SPLIT-V and 833.2 for RLT, a 2.65% difference. The three policy seeds led by +0.223, +0.495 and +0.310 pp. Resampling source groups widened the pooled interval to [+0.058, +0.629]."),
        p("At the six budgets feasible for both learned policies, SPLIT-V led per-frame SPLIT by +0.546 pp [+0.294, +0.799]. The first row is shown for context. Per-frame SPLIT cannot allocate fewer than 392 tokens, so that row is excluded from this contrast."),
        h("What the refit establishes"),
        p("The fresh training run repeats the positive average direction. Earlier UCF101 test comparisons influenced the original method. The held-out selection step reduces that concern for local decisions, but it cannot make the historical benchmark independent of the research process."),
        note("Backbone training took 7.5 minutes. The three SPLIT-V policies took 11.4, 11.5 and 11.5 minutes. The 428.5-second joint pass includes setup, decoding and all heads. Section 7 reports isolated model latency.") ])


def initial_pages() -> list[Sheet]:
    return [environment(), protocol(), reproduction(), arithmetic(), development(), architecture(), adaptation(), refit()]
