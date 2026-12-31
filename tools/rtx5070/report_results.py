"""Assemble the standalone study from the archived experimental evidence on Windows."""

from __future__ import annotations

from statistics import mean
from typing import NamedTuple

from report_cuda import cuda_pages
from report_evidence import agreement, clock_table, hmdb, ssv2_dev, training
from report_initial import initial_pages
from report_pages import Chart, OUT, Prose, Sheet, build, estimate, h, lead, load, note, p, rows, signed, small, tab

SS = "stage4/full/results.json"
UCF = "stage3/final/details.json"
HMDB = "hmdb51/results.json"
SHORT = {"rlt": "RLT", "perframe": "Per-frame", "splitv": "SPLIT-V", "noreuse": "No REUSE"}


class Comparison(NamedTuple):
    name: str
    full: float
    splitv: float
    rlt: float
    splitv_tokens: float
    rlt_tokens: float
    gap: dict[str, float]


def comparisons() -> list[Comparison]:
    data = rows("stage4/transfer_points.csv")
    result: list[Comparison] = []
    for name, path in (("UCF101", UCF), ("SSv2", SS), ("HMDB51", HMDB)):
        points = [r for r in data if r["dataset"]==name]
        source = load(path)
        gap = (source if name=="SSv2" else source["vs_rlt"])["gap_pp"]
        sv, rlt, svt, rt = [mean(float(r[k]) for r in points) for k in ("splitv_pct","rlt_pct","splitv_tokens","rlt_tokens")]
        if abs(sv-rlt-gap["mean"])>1e-9:
            raise ValueError(f"Gap and accuracy means disagree for {name}")
        result.append(Comparison(name, float(points[0]["full_pct"]), sv, rlt, svt, rt, gap))
    return result


def overview() -> Sheet:
    stats = [[x.name, f"{x.full:.2f}", f"{x.rlt:.2f}", f"{x.splitv:.2f}",estimate(x.gap)] for x in comparisons()]
    return Sheet("00","Study summary     /     December 2026","SPLIT-V on the RTX 5070",[
        lead("SPLIT-V improved accuracy over RLT at training-calibrated token budgets on three datasets. At similar measured latency on UCF101, none of five comparisons showed a clear SPLIT-V advantage."),
        Chart("cuda_latency","Accuracy versus measured model time, UCF101, batch 8. Horizontal bars span three trials. The frontier traces the best observed accuracy under a latency limit. RLT reaches the low-latency end of the packed curve. These 496 timed clips use the original models."),
        tab("Final evaluations with freshly trained models. Each compressed score averages the prespecified budgets and three seeds. Gaps are SPLIT-V minus RLT in percentage points (pp).",
            "Dataset|Full (%)|RLT (%)|SPLIT-V (%)|Gap [95% CI]",stats),
        p("At the original 0.4 setting, SPLIT-V took 9.300 ms per clip on Apple M5, 3.692 ms with padded CUDA and 3.245 ms with packed CUDA. RLT took 9.836, 3.040 and 2.274 ms. Removing padding helped RLT more. SPLIT-V still paid for a recurrent selector."),
        note("The reproduction passed all checks. On SSv2, SPLIT-V used 5.19% more tokens than RLT on average. The result compares matched training targets with different realized costs. Sections 6 and 9 detail the mismatch. Sections 7 and 8 examine the time spent selecting and processing tokens.") ])


def official() -> Sheet:
    d = load(SS)
    pts = [[f"{x['target']:.0%}", *[f"{x[k]['top1_pct']:.2f}" for k in SHORT],
            estimate(x["vs_rlt"]["gap_pp"])] for x in d["curve"]]
    if d["phase"]!="final" or d["n"]!=24777 or d["seeds"]!=[0,1,2] or not d["passed"] or d["gap_pp"]["lo"]<=0:
        raise ValueError("Review the completed SSv2 comparison before drawing a positive conclusion")
    ss = comparisons()[1]
    best = max(d["curve"], key=lambda x:x["vs_rlt"]["gap_pp"]["mean"])
    return Sheet("06","Dataset generalization","SSv2 passes the validation criterion",[
        lead(f"On 24,777 official validation videos, SPLIT-V averaged {ss.splitv:.3f}% and RLT {ss.rlt:.3f}%. The lead was {estimate(ss.gap)} pp, a relative accuracy gain of {d['relative_gain_pct']:.2f}%."),
        small("Top-1 (%) averaged over three independent fits. Each row names the retention target on training clips. The last column compares SPLIT-V with RLT in points.", "Retain|RLT|Per-frame|SPLIT-V|No REUSE|Gap [95% CI]",pts),
        Chart("ssv2_validation","The left panel uses actual token counts. The right panel compares methods at each common training target. The largest improvement over RLT occurs at "+f"{best['target']:.0%} retention. The two learned controls give a closer comparison."),
        p(f"The full model reached {ss.full:.3f}% with all 1,568 tokens. The individual full-token results were " + ", ".join(f"{v:.3f}%" for v in d["full"]["seed_pct"]) + ". All 15 model and method combinations used the same videos in a single locked pass."),
        p(f"Across the four budgets, SPLIT-V led per-frame SPLIT by {estimate(d['vs_perframe']['gap_pp'])} pp. Its difference from a separately retrained policy with reuse disabled was {estimate(d['vs_noreuse']['gap_pp'])} pp."),
        note("The lower 95% bound for the four-budget lead exceeds zero. No validation clips entered calibration or model selection.") ])


def ss_budget() -> Sheet:
    d = load(SS)
    joint = load("stage4/full/joint.json")
    costs = joint["settings"]
    targets = [f"{x['target']:.0%}" for x in d["curve"]]
    data: list[list[str]] = []
    for k,label in SHORT.items():
        points = [x[k] for x in d["curve"]]
        tokens = [x["tokens"] for x in points]
        operations = [costs[f"{k}_s{s}/t{i}"]["gflops"] for s in range(3) for i in range(4)]
        data.append([label, *[f"{v:,.1f}" for v in tokens], f"{mean(tokens):.1f}",
                     f"{100*(1-mean(tokens)/1568):.2f}%", f"{mean(operations):.2f}"])
    acc = [[SHORT[k], *[f"{mean(x[k]['seed_pct'][s] for x in d['curve']):.3f}" for s in range(3)],
            f"{mean(x[k]['top1_pct'] for x in d['curve']):.3f}"] for k in SHORT]
    return Sheet("06","Dataset generalization","What the SSv2 budgets bought",[
        lead(f"The mean difference in validation tokens was {signed(d['token_change_pct'])}% for SPLIT-V relative to RLT. The achieved counts show how well the training calibration transferred."),
        small("Mean validation tokens by retention target. The last two columns give overall reduction from 1,568 and total GFLOPs per clip including learned selection.",
              "Method|"+"|".join(targets)+"|Mean|Reduction|GFLOPs",data),
        p("For each fit, 512 eligible training videos set RLT thresholds and policy prices. The maximum absolute deviation from a retention target across the SPLIT-V and no-REUSE calibration points was 0.013 tokens or less. Per-frame selection rounds to the nearest feasible count."),
        tab("Average validation top-1 (%) by training seed. The three runs pair all methods on a common backbone within each seed.","Method|Seed 0|Seed 1|Seed 2|Mean",acc),
        h("Separating the contribution of reuse"),
        p("The no-REUSE ablation trains a 419,075-parameter temporal policy with the reuse action disabled. Like the independent per-frame model it must emit at least 392 coarse tokens. Its temporal state and learned splitting decisions can still make it competitive with SPLIT-V."),
        p(f"At 25% retention the difference from this ablation was {estimate(d['curve'][0]['vs_noreuse']['gap_pp'])} pp. The comparison with RLT also changes the spatial selection rule. Crediting the whole RLT gap to temporal reuse would overstate its role."),
        p("SPLIT-V spent more tokens than RLT at all four validation points. At the smallest target, it used 392.5 versus 370.5. The experiment leaves the gain at exactly equal validation tokens unresolved."),
        note("All four targets are feasible for both controls. The measured timing study uses UCF101 only. The SSv2 arithmetic column cannot establish a speedup.") ])


def domains() -> Sheet:
    data = comparisons()
    table = [[x.name, f"{x.rlt_tokens:.1f}", f"{x.splitv_tokens:.1f}", f"{100*(x.splitv_tokens/x.rlt_tokens-1):+.2f}%",
              f"{100*x.gap['mean']/x.rlt:+.2f}%",f"{x.full-x.splitv:.2f}"] for x in data]
    return Sheet("09","Graphical results","Compression changes the size of the lead",[
        lead("On all three datasets, SPLIT-V’s largest lead over RLT occurs at the smallest token target. At lighter compression, both policies approach the full model’s accuracy."),
        Chart("transfer_generalization","The upper panels show achieved reductions. Below, paired accuracy gaps sit at the RLT reduction for each training target. Intervals describe each budget separately. A positive mean need not imply a gain at every target."),
        small("Averages over each dataset’s grid. Relative changes use RLT as the denominator. The last column measures the full model’s accuracy advantage over SPLIT-V in points.", "Dataset|RLT tokens|SV tokens|Token change|Top-1 change|Full − SV",table),
        p("UCF101 and HMDB51 use seven change thresholds. SSv2 uses four retention targets and a different pretrained model. Its full-token score fell from 82.605% in local development to 63.591% on validation. The public model could have seen the local holdout during earlier fine-tuning."),
        note("The three datasets test a common decision rule with a new fit on each dataset. These measurements do not show that one set of weights generalizes without retraining.") ])


def motion() -> Sheet:
    ss = load(SS)["camera"]
    groups = [("Low","still"),("Middle","middle"),("High","moving")]
    records: list[list[str]] = []
    for label,key in groups:
        g = ss["groups"][key]
        records.append([label, f"{g['n']:,}", f"{g['median_px_step']:.2f}", *[f"{g['mean_pct'][m]:.2f}" for m in ("rlt","splitv")],
                        estimate(g["gap_pp"])])
    return Sheet("09","Graphical results","Camera motion and unequal token spending",[
        lead(f"On SSv2 the high-motion group’s lead minus the low-motion group’s lead was {estimate(ss['moving_minus_still_pp'])} pp. The groups also received different numbers of tokens."),
        Chart("transfer_camera","UCF101 reverses direction at high motion. On HMDB51 the advantage falls from +2.490 pp on static shots to +0.884 on moving shots. The right panel shows why these comparisons cannot isolate a causal effect of camera movement."),
        small("SSv2 validation. Motion is the median estimated global displacement per sampled frame step. The final column compares top-1 in percentage points.", "Group|Clips|Pixels|RLT (%)|SPLIT-V (%)|Gap [95% CI]",records),
        p("For UCF101 and SSv2 the motion proxy uses the median of valid affine fits over 15 adjacent pairs. Training clips set the cutoffs. For SSv2, 1,000 training clips yielded thresholds of 2.18 and 5.30 pixels. HMDB51 uses human camera tags from the original filenames [9]."),
        note(f"SSv2 had {ss['failed_pairs']:,} invalid pair estimates and {ss['invalid_evaluation_clips']} videos without a usable estimate. UCF101 had one such video. These omissions apply only to motion summaries. Actor motion, zoom and class mix also affect the proxy.") ])


def statistics() -> Sheet:
    u,ss,hm = load(UCF), load(SS), load(HMDB)
    data: list[list[str]] = []
    for dataset,source,controls in (("UCF101",u,("rlt","perframe")),("SSv2",ss,("rlt","perframe","noreuse")),
                                    ("HMDB51",hm,("rlt","perframe","noreuse"))):
        for key in controls:
            effect = source if dataset=="SSv2" and key=="rlt" else source["vs_"+key]
            data.append([dataset, SHORT[key], *[signed(v["mean"]) for v in effect["seed_gaps_pp"]],
                         estimate(effect["gap_pp"]), f"{effect['token_change_pct']:+.2f}%"])
    return Sheet("10","Statistical analysis","How much of the difference is resolved?",[
        lead("The primary paired intervals exclude zero in favor of SPLIT-V on all three datasets. The size of the effect depends on which baseline and budgets enter the comparison."),
        small("SPLIT-V minus each control in pp. The final column gives the change in mean retained tokens relative to that control over the same feasible points.", "Dataset|Control|Seed 0|Seed 1|Seed 2|Mean gap [95% CI]|Tokens",data),
        h("Paired intervals keep each video’s outcomes together"),
        p("For every video, take the difference between the two 0-or-1 correctness indicators. Average these differences across paired seeds and eligible budgets, then multiply the mean over videos by 100. This gives an absolute change in percentage points. Dividing this change by the control accuracy in percent gives a relative gain as a fraction."),
        p("The procedure draws 2,000 bootstrap samples with replacement and reports the 2.5th and 97.5th percentiles. The primary UCF101 and SSv2 analyses resample videos with random seed 0. Resampling UCF101’s 707 source groups as clusters still gives a positive lower bound. On HMDB51, resampling unique IDs preserves every split occurrence and gives the three splits equal weight."),
        h("What remains uncertain"),
        p("These intervals condition on the trained models. They capture video sampling uncertainty, with limited evidence about future training seeds. For example, UCF101 seed 0 led by +0.223 pp but its individual interval was [−0.049, +0.517]. The three policy seeds share a backbone on UCF101. SSv2 and HMDB51 refit it for each seed."),
        note("The control comparisons omit the sub-392-token target on UCF101 and HMDB51 where required. Secondary budget, ablation, subgroup and time comparisons are exploratory, without multiplicity adjustment. Timing ranges reflect only three observed repeats.") ])


def architecture_detail() -> Sheet:
    source = {(d["method"],d["seed"]):d for d in rows("stage2/development_summary.csv")}
    scores: list[list[str]] = []
    costs: list[list[str]] = []
    for policy in ("base","wide","feat4","roll8"):
        pooled = source[policy,"mean"]
        indiv = [source[policy,str(s)] for s in range(3)]
        ci = f"[{float(pooled['lo_pct']):.3f}, {float(pooled['hi_pct']):.3f}]"
        scores.append([policy,*[f"{float(d['top1_pct']):.3f}" for d in [*indiv,pooled]],ci])
        costs.append([policy, *[f"{float(d['policy_minutes']):.1f}" for d in indiv],
                      f"{float(pooled['reduction_pct']):.1f}%", signed(float(pooled["vs_rlt_mean_pp"])),
                      f"{float(pooled['dev_gflops'])-float(source['rlt','mean']['dev_gflops']):+.3f}"])
    return Sheet("04","Policy architecture experiments","Why the same policy has two scores",[
        lead("Recipe D scored 96.453% at token targets and 96.356% at compute targets. These scores use the same learned weights. The second test charges the selector against the available arithmetic."),
        tab("Held-out top-1 (%) at the training-calibrated GFLOP targets. Intervals apply to the mean accuracy. Paired differences on the preceding page determine selection.",
            "Policy|Seed 0|Seed 1|Seed 2|Mean|95% CI",scores),
        p("At the tightest target, RLT used 371.3 tokens and 21.738 GFLOPs on fitting clips. The seed-0 base policy used 348.3 tokens and 21.739 GFLOPs. Its 1.749 GFLOP selection cost left fewer operations for the transformer."),
        tab("Fit duration in script minutes per seed. The last two columns compare held-out top-1 and actual GFLOPs with RLT. Calibration residuals on training data are smaller.",
            "Policy|Seed 0|Seed 1|Seed 2|Token cut|Gap (pp)|Δ GFLOPs",costs),
        h("Interpreting the larger models"),
        p("The wider model has 1.36 million parameters. Its extra capacity did little for average accuracy. Four feature blocks cost 4.25 additional GFLOPs for selection, reducing average retained length by about 62 tokens relative to the base policy. Any improvement in the representation must offset that loss."),
        p("Eight rollouts change the training estimate of the policy gradient without changing inference architecture. The largest gain came from seed 1, where the base policy had its lowest score. The upper interval endpoint is just above the adoption threshold. A small benefit remains plausible."),
        note("Each fit uses the same held-out backbone. Seven RLT targets receive equal weight. The per-target, per-seed counts and costs are in stage2/development_points.csv. Inference time was measured separately on the original policies.") ])


def conclusions() -> Sheet:
    ss = load(SS)
    nr = ss["vs_noreuse"]["gap_pp"]
    conclusion = "The paired SSv2 interval supports a small additional gain from the reuse action." if nr["lo"]>0 else "The SSv2 comparison leaves uncertain how much the reuse action adds."
    return Sheet("11","Conclusions and limitations","When to choose SPLIT-V",[
        lead("SPLIT-V leads at common training targets. It used 5.19% more tokens than RLT on SSv2 validation. For a strict RTX 5070 latency limit, the evidence favors testing RLT first."),
        h("Accuracy at a fixed target"),
        p(f"The Mac checkpoints reproduced within the prespecified tolerances. The locked UCF101 refit led RLT by +0.342 pp. That direction held on SSv2 ({signed(ss['gap_pp']['mean'])} pp) and HMDB51 (+1.508 pp). The strongest evidence comes from the official SSv2 validation split, which remained outside the development process."),
        p(conclusion+" The average effect was +0.160 pp at 0.55% fewer tokens than the no-REUSE control. On HMDB51 the corresponding interval includes zero. The lead over RLT reflects more than the reuse action alone. Camera subgroups differ in class mix and actual spending, so a motion-specific mechanism remains unproven."),
        h("What to keep"),
        p("Keep the original 419,075-parameter recipe D. D led B narrowly. No increase in capacity, depth or rollouts met the adoption rule. Backbone tuning raised both main scores slightly and failed to widen the lead. The result against the shuffled control illustrates why an equally tuned comparator matters."),
        p("Packing improved the two main compressed settings at batch 8, especially for RLT. For a single clip, the lack of padding leaves less to save and selector overhead becomes prominent. The M5 comparison includes changes in hardware, kernels and software. It cannot measure the effect of CUDA alone."),
        h("The most informative next experiment"),
        p("Reduce recurrent policy latency first. At the 0.4 reference setting the packed selector alone costs about 1.07 ms per clip more than RLT selection, exceeding the total latency difference. Compare a cheaper selector with both original policies on preselected development clips and charge all selection work to the clock."),
        p("Then isolate motion with controlled pans, shuffled displacement and matched subgroup budgets. Keep an untouched evaluation split for confirmation. Longer clips and a larger backbone would change the operating regime and require fresh evidence."),
        note("All planned experiment stages ran. Camera-following reuse was conditional on an unsuccessful SSv2 comparison. Longer sequences, a larger backbone and lighter policies remain proposals.") ])


def audit() -> Sheet:
    jobs = rows("../../jobs.csv")
    counts = {key: sum(x["status"]==key for x in jobs) for key in ("included","interrupted","failed","superseded")}
    return Sheet("11","Conclusions and limitations","Decisions, interruptions and scope",[
        lead(f"The run index contains {counts['included']} included jobs. It also preserves {counts['interrupted']} interrupted fits, {counts['failed']} failed run and {counts['superseded']} superseded jobs separately from the reported measurements."),
        small("Experimental checklist. Completion and adoption are separate decisions.", "Stage|Decision|Criterion and outcome",[
            ["0   Reproduce","Passed","All three differences within the declared tolerances"],
            ["1   Recipe","Keep D","Highest mean on groups 23–25, narrow margin over B"],
            ["2   Architecture","Keep base","No +0.3 pp mean gain with all seeds positive"],
            ["3   Adaptation","Omit","No seed widened the lead by 0.3 pp"],
            ["4   SSv2","Passed","Lower 95% bound for the mean lead exceeds zero"],
            ["HMDB51","Completed","All three splits, all three seeds and camera annotations"],
            ["5   CUDA","Completed","Isolation checks, three trials at batches 1, 8 and 32"]]),
        h("What failed and how it affected the analysis"),
        p("One UCF101 training video reported 348 frames but decoded to 275. A randomly drawn window failed during per-frame training. A full training-file audit found 153 inconsistent lengths. The corrected sampler uses decoded counts for random windows. All earlier development results were excluded and that stage was refitted. Centre views remained fixed."),
        p("Windows updates interrupted the pilot no-REUSE fit and the third full SSv2 SPLIT-V fit. The latter stopped before its first checkpoint. Both affected fits restarted from initialization. Previously completed fits were preserved and verified. No out-of-memory error required reducing batch size."),
        h("What the timing can establish"),
        p("Throughput is for the model, excluding video ingestion. No service-level latency, memory bandwidth or Tensor Core occupancy measurement is available. Background desktop load, three trials, the small timing subset, a single Mac run and one changed class decision limit interpretation. Only batch 8 has a matched Mac reference."),
        note("No official validation clip was used to tune a price, change a checkpoint or choose a model. The independent timing exercise reused the historical UCF101 subset for comparability. Original runs, failed attempts and the locked refits remain separate.") ])


def reference(label: str, source: str, link: str) -> Prose:
    return Prose(f'<b>{label}</b>   <link href="{link}" color="#155AA9">{source}</link>', "reference")


def references() -> Sheet:
    root = "https://github.com/gurshh-rain/split-v"
    commit = "a0ae97a970b5084369d3d729c9d5c121d947d5a1"
    hf = "https://huggingface.co/MCG-NJU/videomae-small-finetuned-"
    return Sheet("11","References and reproducibility","Sources and research records",[
        h("Original research and protocol"),
        reference("[1]", "Gurshaan Gill. SPLIT-V: Learning Spatio-Temporal Split-or-Reuse Policies for Efficient Video Transformers. Original manuscript, paper/main.pdf.", f"{root}/blob/{commit}/paper/main.pdf"),
        reference("[2]", "Gill. SPLIT-V project and README at the phase02 revision. The supplied runs/phase2_ucf101 archive provides eval_phase4_seeds.json, per-clip predictions, timing_breakdown.json, training logs and original checkpoints.", f"{root}/tree/{commit}"),
        reference("[3]", "Gill. SPLIT-V on the RTX 5070: test plan. 26 December 2026. Local protocol, plans/5070_test_plan.pdf.", f"{root}/blob/{commit}/plans/5070_test_plan.pdf"),
        h("Hardware, starting models and datasets"),
        reference("[4]", "NVIDIA. GeForce RTX 5070 family specifications. Desktop RTX 5070 column.", "https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/"),
        reference("[5]", "MCG-NJU. VideoMAE Small fine-tuned on Kinetics. Model revision 1bf2b82c8096.", hf+"kinetics/tree/1bf2b82c809609f5df1ea7648aee577e2e486b63"),
        reference("[6]", "MCG-NJU. VideoMAE Small fine-tuned on SSv2. Model revision 55947f6dd36a.", hf+"ssv2/tree/55947f6dd36aaeff50bcc796a2d93d8e3c0246ad"),
        reference("[7]", "University of Central Florida, CRCV. UCF101 data and action recognition splits.", "https://www.crcv.ucf.edu/data/UCF101.php"),
        reference("[8]", "Qualcomm. Something-Something V2 research dataset, training and validation annotations.", "https://www.qualcomm.com/developer/software/something-something-v-2-dataset/downloads"),
        reference("[9]", "Brown University, Serre Lab. HMDB51 original videos and split protocol. The setup record links the metadata table, split instructions and pinned MichiganNLP mirror.", "https://serre.lab.brown.edu/hmdb51.html"),
        h("How to trace each measurement"),
        p("In the results folder, jobs.csv records commands, seeds, time, GPU telemetry and log paths. The files checkpoints.csv and manifest.csv hold SHA-256 digests. The joint_points.csv table checks accuracy, token counts and GFLOPs against the per-clip predictions. The runs folder preserves the predictions, calibration and analysis locks, individual JSON records and separate timing and profiler streams."),
        p("The companion code contains SETUP.md, the Windows package lock, ROADMAP.md with the ordered commands, and EXPERIMENTS.md with decision details. The plotting scripts read saved outputs. Licensed videos and trained weights remain local."),
        h("Rebuilding the document"),
        p("The report reads the exported results and vector figures. Its build scripts use ReportLab 4.4.9 and pypdf 6.21.4 on Windows with Cambria and Segoe UI. Rebuilding the PDF requires no video decoding or GPU inference."),
        note("Source revision a0ae97a970b5084369d3d729c9d5c121d947d5a1. The local study code and report are separate from Gill’s manuscript. This document reports one desktop configuration and a historical M5 reference.") ])


def primary_pages() -> list[Sheet]:
    cuda = cuda_pages()
    start = initial_pages()
    return [overview(), *start[:6],architecture_detail(),*start[6:],training(),ssv2_dev(),official(),ss_budget(),hmdb(),
            cuda[0],clock_table(),*cuda[1:],agreement(),domains(),motion(),statistics()]


def all_pages() -> list[Sheet]:
    return [*primary_pages(), conclusions(), audit(), references()]


if __name__ == "__main__":
    build(all_pages(), OUT / "SPLIT_V_RTX5070_Results.pdf")
