"""Supporting tables for the three datasets and the two CUDA layouts."""

from __future__ import annotations

from statistics import mean

from report_cuda import KEYS, sample
from report_pages import Chart, Sheet, estimate, h, lead, load, note, p, rows, signed, small, tab

METHODS = {"backbone": "Backbone", "perframe": "Per-frame", "splitv": "SPLIT-V", "noreuse": "No REUSE"}


def training() -> Sheet:
    data: list[list[str]] = []
    total_seconds: list[float] = []
    for method, label in METHODS.items():
        pilot = load(f"stage4/pilot/{method}_s0.json")
        fitted = [load(f"stage4/full/{method}_s{i}.json") for i in range(3)]
        wall = [d["wall_seconds"] for d in fitted]
        total_seconds.extend(wall)
        peaks = [max(d["peak"][0][k] for d in fitted) / 2**20 for k in ("peak_allocated_bytes","peak_reserved_bytes")]
        activity = mean(d["device"]["gpu_pct_mean"] for d in fitted)
        data.append([label, f"{pilot['wall_seconds']/60:.1f}", *[f"{t/60:.1f}" for t in wall],
                     f"{peaks[0]:,.0f} / {peaks[1]:,.0f}", f"{activity:.1f}%"])
    return Sheet("06", "Dataset generalization", "Training cost on Something-Something V2", [
        lead(f"The 12 successful full-data fits took {sum(total_seconds)/3600:.2f} hours on one GPU. SPLIT-V and its no-REUSE control each took just over three hours per seed."),
        tab("Elapsed process minutes, including initialization. For the full fits, memory is the maximum allocated / reserved MiB and activity is the mean of three device-wide averages.",
            "Component|Pilot|Seed 0|Seed 1|Seed 2|Peak MiB|Activity",data),
        p("The 20% pilot used 33,435 training clips. Each full run used 167,173. A separate 1,740 clips stayed out of local fitting and calibration. The 174-way public checkpoint already had SSv2 fine-tuning, so the held-out local development clips could be familiar to the starting network."),
        h("Why shorter video files did not make training cheap"),
        tab("Single-worker preparation on 512 fitting examples per dataset. Each time includes open, decode and crop. The p90 value is the 90th percentile.",
            "Sample|Duration (s)|Frames|Mean (ms)|p90 (ms)", [
            ["UCF101 development protocol", "7.29", "189.1", "13.2", "19.1"],
            ["HMDB51 split 1", "3.20", "94.9", "16.2", "22.4"],
            ["SSv2 full", "3.72", "43.8", "21.6", "29.3"]]),
        p("The SSv2 loader reads a WebM video through its end and resizes sampled frames. The AVI loaders can stop at the final requested frame. Preparing an SSv2 example took 64% longer than a UCF101 example on average. Once prepared, both inputs have exactly the same tensor shape."),
        p("On this host, restricting the main training process to the performance cores while leaving decoder workers unrestricted increased the observed rate from about 58 to 75 clips/s in two successive comparisons. Different clips and masks entered these windows. The observation guided scheduling only."),
        note("The preparation probe used eight warm-up items and ran alongside training. Data loading can overlap GPU work. The table of fit durations excludes interruptions, calibration and evaluation. RLT uses the shared backbone and needs no policy fit.") ])


def ssv2_dev() -> Sheet:
    pilot = load("stage4/pilot/results.json")
    full = load("stage4/full_dev/results.json")
    points: list[list[str]] = []
    for key, label in (("full","All tokens"), ("rlt","RLT"), ("perframe","Per-frame"), ("noreuse","No REUSE"), ("splitv","SPLIT-V")):
        before = pilot["full"]["top1_pct"] if key=="full" else mean(r[key]["top1_pct"] for r in pilot["curve"])
        after = full["full"]["seed_pct"] if key=="full" else [mean(r[key]["seed_pct"][s] for r in full["curve"]) for s in range(3)]
        points.append([label, f"{before:.3f}", *[f"{v:.3f}" for v in after], f"{mean(after):.3f}",
                       estimate(full["full_minus_pilot_seed0"][key]["gap_pp"])])
    return Sheet("06","Dataset generalization","The pilot and full fits on the same clips",[
        lead("With seed 0 fixed, full training improved SPLIT-V by 1.509 pp on the 1,740 development clips. RLT also improved, by 1.034 pp."),
        small("SSv2 development top-1 (%). Compressed rows average four targets. Only seed 0 has a pilot counterpart. The final column pairs those two fits.", "Method|Pilot|Full 0|Full 1|Full 2|Mean full|Seed 0 change [95% CI]",points),
        Chart("ssv2_development","The full-data fits improved all five point estimates. The interval for the uncompressed model includes zero. Training size, update count and calibration pool changed together."),
        p("The public checkpoint scored 85.460% before local training. Full-token top-1 fell to 81.839% in the pilot and averaged 82.605% across the three full fits."),
        p("The pilot lead over RLT was +3.966 pp [3.161, 4.814]. The three full seeds led by +4.440, +4.253 and +4.210 pp, averaging +4.301 [3.635, 5.014]."),
        note("Model choice came from UCF101 development. The same SSv2 models and calibration settings were locked for development and official validation before this comparison.") ])


def hmdb() -> Sheet:
    data = load("hmdb51/results.json")
    values = [[str(x["tau"]), *[f"{x[k]['top1_pct']['mean']:.2f}" for k in ("rlt","splitv")],
               f"{x['rlt']['tokens']:.1f}", f"{x['splitv']['tokens']:.1f}", signed(x["vs_rlt_pp"]["mean"])] for x in data["curve"]]
    return Sheet("06", "Dataset generalization", "HMDB51 favors SPLIT-V in all nine fits", [
        lead("SPLIT-V averaged 74.489% against 72.981% for RLT, with 0.17% more tokens. Full-token accuracy was 76.507% across three official splits and three seeds each."),
        Chart("hmdb51_splits","All nine seven-budget means are positive. The benefit is concentrated at small budgets. At τ = 0.025 the sign reverses. Intervals cluster repeated test appearances by video identity."),
        small("Three equally weighted splits. The accuracy columns show top-1 on 1,530 test clips per split.", "τ|RLT (%)|SPLIT-V (%)|RLT tokens|SV tokens|Gap (pp)",values),
        p("Each split used 3,570 fitting videos, three independent backbones and nine learned selectors. At the six budgets feasible for both controls, SPLIT-V led per-frame SPLIT by +0.399 pp. Its +0.139 pp lead over the no-REUSE control remains inconclusive."),
        note("The original, unstabilized split lists include 6,766 distinct files versus 6,849 clips in the catalogue [9]. All listed videos decoded. The split lists determined inclusion. The three test lists contain 4,243 distinct videos.") ])


def clock_table() -> Sheet:
    times = sample()
    table: list[list[str]] = []
    for method,label in KEYS.items():
        for layout in ("padded","packed"):
            d = times[layout,method]
            timing = [float(d["ms_clip"+suffix]) for suffix in ("","_min","_max")]
            table.append([label,layout, f"{timing[0]:.3f} [{timing[1]:.3f}, {timing[2]:.3f}]",
                          *[f"{float(d[k]):.3f}" for k in ("backbone_ms","transformer_ms")],
                          f"{float(d['gflops']):.2f}",f"{float(d['speedup_full']):.2f}×"])
    apple: list[list[str]] = []
    for method,label in KEYS.items():
        x = times["padded",method]
        apple.append([label,*[f"{float(x[key]):.1f}" for key in ("mac_tokens","mac_processed")],
                      f"{float(x['mac_ms'])-float(x['mac_select_ms']):.3f}",f"{float(x['mac_transformer_ms']):.3f}",
                      f"{float(x['mac_clips_s']):.1f}", f"{float(x['mac_top1_pct']):.2f}"])
    return Sheet("07","CUDA performance","Timing ranges for the original settings",[
        lead("At batch 8, packed SPLIT-V at the 0.4 target ran 1.38× as fast as its full-token baseline. Packed RLT ran 1.97× as fast as that same baseline."),
        small("RTX medians in ms/clip with the minimum and maximum of three trials. Backbone includes embedding, assembly and encoder. GFLOPs count valid tokens and selection. Speed compares to full in the same layout.",
            "Method|Layout|Total [range]|Backbone|Encoder|GFLOPs|Speed",table),
        small("Apple M5 reference [2], single observation, same timed clips. The original selector and token prices are used on both platforms. Times are milliseconds per clip.", "Method|Valid|Padded|Backbone|Encoder|Clips/s|Top-1 (%)",apple),
        p("SPLIT-V at the 0.4 target and RLT at τ = 0.4 require nearly the same arithmetic per clip. The recurrent policy, kernel shapes and variable batch lengths lead to different measured times. This is why a cost estimate alone cannot decide which system to use."),
        note("The companion timing_summary.csv includes all 172 settings. It reports per-component ranges, clips/s, retained and processed lengths, peak memory, activity, top-1 and speedups. Direct M5 ratios exist only for settings with a measured counterpart.") ])


def agreement() -> Sheet:
    parity = load("stage5/parity.json")
    tests: list[list[str]] = []
    for key in (k.split("/")[1] for k in parity if k.startswith("fp32/")):
        a,b = [parity[mode+"/"+key] for mode in ("fp32","bf16")]
        tests.append([key, f"{min(a['lengths']):,}–{max(a['lengths']):,}", f"{a['max_error']:.2e}",
                      f"{b['max_error']:.6f}",f"{max(a['cross_clip_max'],b['cross_clip_max']):g}"])
    data = [x for x in rows("stage5/layout_agreement.csv") if x["trial"]=="0"]
    details: list[list[str]] = []
    for bs in ("1","8","32"):
        group = [x for x in data if x["bs"]==bs]
        details.append([bs, str(len(group)), f"{sum(int(x['n']) for x in group):,}",
                        *[str(sum(int(x[key]) for x in group)) for key in ("token_count_changes","class_changes")]])
    return Sheet("08","Packed attention","One prediction changed in the timing set",[
        lead("All 60 top-1 decisions agreed in the pre-timing check. The broader BF16 comparison found one difference among 41,840 paired clip and setting combinations."),
        tab("Six fitting clips under each mask. Maximum absolute logit errors compare packed with padded execution. The last column measures the effect on other clips of perturbing a single clip.",
            "Mask|Token range|FP32|BF16|Cross-clip effect",tests),
        p("Each perturbation changed its own output vector. The other five clips were unaffected. The tests also checked retained embeddings, coverage and run lengths before the encoder. They exercise extreme length variation as well as normal RLT and learned masks."),
        tab("Comparisons per repeat. The same videos occur under multiple settings. All three repetitions located the same difference.", "Batch|Settings|Clip × setting pairs|Count changes|Class changes",details),
        h("A reproducible disagreement at batch 8"),
        p("The clip v_FieldHockeyPenalty_g04_c02 appears at position 157 in the ordered list. For the locally calibrated seed-0 selector at τ = 0.6, both paths used 528 tokens. Padded inference predicted FieldHockeyPenalty. Packed inference predicted FrisbeeCatch, lowering accuracy at that setting by 1/496, or 0.202 pp."),
        p("Low-precision kernels can differ in accumulation order. The archive cannot isolate which operation changed this decision. The measurements support close agreement and clip isolation on the tested cases. They leave open the error rate on unseen data."),
        note("The full scientific evaluations used the padded reference. The performance figures retain each layout’s own predictions. No trial or video was removed to restore agreement.") ])


def evidence_pages() -> list[Sheet]:
    return [training(), hmdb(), clock_table(), agreement()]
