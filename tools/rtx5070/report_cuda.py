"""Measured model latency, layout agreement and operator-level checks."""

from __future__ import annotations

from report_pages import Chart, Sheet, h, lead, note, p, rows, signed, small, tab

KEYS = {"full": "Full", "rlt_0.4": "RLT 0.4", "mac_knob_0.4": "SV 0.4", "rlt_0.8": "RLT 0.8", "mac_knob_0.8": "SV 0.8"}


def sample() -> dict[tuple[str,str],dict[str,str]]:
    return {(r["layout"],r["method"]):r for r in rows("stage5/timing_summary.csv") if r["bs"]=="8"}


def pair(a: str, b: str) -> str:
    return f"{float(a):.2f} / {float(b):.2f}"


def platform() -> Sheet:
    times = sample()
    data: list[list[str]] = []
    for name, label in KEYS.items():
        pad, pack = times["padded",name], times["packed",name]
        data.append([label,pair(pad["mac_select_ms"], pad["mac_ms"]),pair(pad["selection_ms"],pad["ms_clip"]),
                     pair(pack["selection_ms"],pack["ms_clip"]), f"{float(pad['speedup_mac']):.2f}×", f"{float(pack['speedup_mac']):.2f}×"])
    return Sheet("07","CUDA performance","The platform change reverses one ranking",[
        lead("At τ = 0.4, SPLIT-V finished ahead of RLT on the M5. On the RTX, RLT finished first in both layouts. The smaller time to select tokens drove much of this difference."),
        tab("Selection / total milliseconds per clip. Both speedups divide M5 time by CUDA time. SV uses the original seed-0 selector with the saved 0.3698 and 0.2285 training targets.",
            "Method|M5|Padded|Packed|M5 / pad|M5 / pack",data),
        Chart("platform_latency","The large platform difference persists even with padding. Error bars span the three RTX trials. The supplied M5 file contains one observation per method, without a trial range."),
        p("The timing subset uses NumPy seed 1234 and 512 original UCF101 test clips in the Mac order. At batch 8 the first 16 clips warm up the model. Measurements use the same remaining 496. The RTX schedule randomizes the order of complete method trials. The original M5 loop interleaved methods within each batch."),
        note("CUDA synchronized before embedding and after embedding, selection, assembly and the encoder through argmax. Model time excludes loading, decoding, input transfer and normalization. Medians are component-wise. Each of ten pre-run GPU samples showed 1–2% activity. Windows display clients remained open. No training overlapped.") ])


def equal_time() -> Sheet:
    matches = [r for r in rows("stage5/time_pairs.csv") if r["within_5pct"]=="True"]
    data = [[r["layout"].capitalize(), r["splitv"].split("_")[1], r["rlt"].split("_")[1],
             pair(r["splitv_ms"],r["rlt_ms"]),pair(r["splitv_pct"],r["rlt_pct"]),
             f"{signed(float(r['gap_pp']))} [{signed(float(r['lo_pp']))}, {signed(float(r['hi_pp']))}]"] for r in matches]
    return Sheet("07","CUDA performance","No clear SPLIT-V lead at similar latency",[
        lead("Five of 98 pairs fell within the 5% latency window at batch 8. Two pointwise intervals favored RLT. The other three included zero."),
        small("Each pair reads SPLIT-V / RLT. Thresholds identify the training targets. Each layout includes all 49 comparisons, with only the time matches printed here.", "Layout|SV τ|RLT τ|ms per clip|Top-1 (%)|Gap, pp [95% CI]",data),
        Chart("cuda_throughput","Throughput is the reciprocal of amortized clip latency. At fixed throughput, the compact RLT and per-frame settings are competitive. The highest measured per-frame accuracy comes from one historical selector on the timing subset."),
        p("Packed SPLIT-V at τ = 0.4 reached 95.09% at 3.213 ms per clip. RLT at τ = 0.1 reached 96.17% at 3.129 ms. The absolute gap was −1.075 pp, or −1.12% relative to RLT. The faster selector let RLT spend more time processing tokens."),
        note("These are local training calibrations averaged across SPLIT-V seeds within each trial. Matches require the ratio of the larger to smaller median latency to be at most 1.05. Token counts may differ. Scores use the same 496 clips as timings. Intervals omit uncertainty from time matching and multiple comparisons.") ])


def across_batches() -> Sheet:
    numbers = rows("stage5/timing_summary.csv")
    index = {(r["bs"],r["layout"],r["method"]):r for r in numbers}
    data: list[list[str]] = []
    for label,n in (("Full","full"),("RLT 0.4","rlt_0.4"),("SV 0.4","splitv_0.4"),("RLT 0.8","rlt_0.8"),("SV 0.8","splitv_0.8")):
        data.append([label,*[pair(index[bs,"padded",n]["ms_clip"],index[bs,"packed",n]["ms_clip"]) for bs in ("1","8","32")],
                     f"{float(index['32','packed',n]['speedup_padded']):.2f}×"])
    return Sheet("07","CUDA performance","Batch size changes the practical comparison",[
        lead("At batch 1 there is no inter-clip padding to remove. At batch 32, RLT at τ = 0.4 falls from 3.45 to 2.04 ms per clip with packing, a 1.69× speedup."),
        tab("Median padded / packed milliseconds per clip. SV uses the same local seed-0 policy at all three sizes. The final column divides padded by packed time at batch 32.",
            "Method|Batch 1|Batch 8|Batch 32|32 ratio",data),
        Chart("cuda_speedup","At batch 8 the speedup is measured against the all-token model in each layout. Bars show extreme ratios of the observed trial endpoints. Each SPLIT-V point includes three locally calibrated policy seeds."),
        p("For one clip, packed SPLIT-V took about 13 ms at both low budgets, compared with about 8 ms for all tokens. The recurrent selector has eight sequential decisions per clip. Larger batches share the overhead of launching these operations across clips."),
        note("Two warm-up batches left 510, 496 and 448 timed clips respectively. Summing only the same final 448 IDs from the saved batch times changed median latency by at most 1.63% across the 48 shared settings. Batch 32 was unchanged. All 172 primary combinations retain their original medians and ranges in the data tables.") ])


def packing() -> Sheet:
    times = sample()
    data = []
    for method, label in KEYS.items():
        a,b = times["padded",method],times["packed",method]
        data.append([label, f"{float(a['tokens']):.1f}", f"{float(a['processed']):.1f}", f"{float(a['padding_overhead_pct']):.1f}%",
                     f"{float(b['speedup_padded']):.3f}×", f"{float(b['top1_pct']):.2f}"])
    return Sheet("08","Packed attention","Padding costs RLT more at batch 8",[
        lead("At τ = 0.4 the padded RLT batch processed 64% more positions than it retained. The matched SPLIT-V batch paid about 27% extra. Packing removes both surcharges."),
        tab("Reference settings on the timed subset. Overhead uses valid tokens as the denominator. Top-1 is packed accuracy on the 496 clips.", "Method|Valid|Padded|Overhead|Pack gain|Top-1 (%)", data),
        Chart("cuda_packing","The two compressed policies with nearly equal valid lengths process different padded workloads. Removing that difference particularly benefits RLT. Full-token times barely move."),
        p("Padded attention uses a key mask and pads every clip to the batch maximum. The packed path gathers retained embeddings in clip order, builds 32-bit cumulative offsets and calls PyTorch’s efficient attention operator over separate segments. Projections and feed-forward layers also skip padding. Segment reductions preserve coverage-weighted pooling."),
        note("The implementation calls the internal ATen efficient attention operator directly on this pinned build. Deployment on another release or GPU requires rechecking support and numerical isolation. This implementation covers inference only.") ])


def memory() -> Sheet:
    times=sample()
    data=[]
    for n, label in KEYS.items():
        a,b = times["padded",n],times["packed",n]
        data.append([label,*[f"{float(a[k]):.1f} / {float(b[k]):.1f}" for k in ("peak_allocated_MiB","peak_reserved_MiB","gpu_pct","clips_s")]])
    return Sheet("08","Packed attention","Peak allocation and reservation differ",[
        lead("Batch 32 fit without reducing the batch. Across those trials the highest allocated peak was 1,175 MiB padded and 1,101 MiB packed. Both layouts reached 1,546 MiB reserved."),
        Chart("cuda_memory","Allocated memory counts live PyTorch storage. Reserved memory includes cached blocks. Reducing the number of active tokens does not guarantee that the allocator will return memory to the system."),
        small("Batch 8 medians, padded / packed. Activity is the driver’s device-wide rolling utilization reading. It covers all processes and cannot isolate Tensor Core occupancy.", "Method|Allocated MiB|Reserved MiB|Activity (%)|Clips/s",data),
        p("Peak counters reset after two warm-up batches. They include model storage, batch preparation on the device and temporary allocations. They exclude other applications and memory outside the PyTorch allocator. The maximum sampled total device use was 3,938 MiB during the standalone timing run."),
        note("The 516 timing trials took 24.6 minutes in one process. Device activity averaged 67.2% and power averaged 121.9 W over the whole job, including setup. The highest recorded temperature was 71 °C. This protocol measures model execution. It does not measure sustained video service throughput.") ])


def operators() -> Sheet:
    times = rows("stage5/timing_components.csv")
    data=[]
    for key in ("rlt_0.4","mac_knob_0.4","rlt_0.8","mac_knob_0.8"):
        a,b=[next(r for r in times if r["method"]==key and r["layout"]==mode) for mode in ("padded","packed")]
        data.append([KEYS[key],*[pair(a[k],b[k]) for k in ("selection","attention_ms","remaining_ms","ms_clip")]])
    return Sheet("08","Packed attention","Where the saved time goes",[
        lead("RLT at τ = 0.4 saved 0.766 ms per clip. Its encoder attention kernels accounted for about 0.382 ms of the difference. Other transformer operations also got faster."),
        Chart("cuda_breakdown","Batch 8. Each bar uses the trial with median total time. The attention component comes from a separate profiler pass. Remaining encoder time subtracts that estimate from the timed transformer stage."),
        small("Padded / packed milliseconds per clip. Selection includes any coarse attention. The profiler isolates only the 12 main encoder attention calls per batch.", "Method|Selection|Attention|Other encoder|Total",data),
        p("The 42 profiler records cover seven settings, two layouts and three trials. Each record combines eight traces for 744 attention calls over 496 measured clips. Every trace excluded two warm-up batches. Component attribution is approximate because instrumentation changes execution."),
        note("For packed SPLIT-V at the Mac 0.4 setting, selection took about 1.13 ms per clip against 0.06 ms for RLT. Selection happens before packing. Differences between selector times across layouts reflect run variability and cannot be attributed to the packed attention operator.") ])


def cuda_pages() -> list[Sheet]:
    return [platform(),equal_time(),across_batches(),packing(),memory(),operators()]
