# SPLIT-V on the RTX 5070

**Local CUDA environment verified.** The datasets and two public VideoMAE checkpoints are on disk. The original UCF101 checkpoints, timings and predictions are in `runs/phase2_ucf101`. Keep this folder read-only during experiments. Write new runs under `runs/rtx5070`.

## Use this workspace

The archived layout uses `outputs/split-v` for the repository and `work` at the workspace root. For a fresh checkout, copy the reporting utilities in `tools/rtx5070` into that workspace's `work` directory. The tools expect generated study folders next to the repository. The checked-in `reports` tree holds the published tables and figures. Its checksum lists describe the separate original delivery archives, including raw files excluded from Git.

Start PowerShell in the folder containing this file. Keep the sibling workspace directory `..\..\work` with the clone. The interpreter, Python installation and caches are project-local. No global Python or execution-policy change is needed.

```powershell
$py = (Resolve-Path '..\..\work\venv\Scripts\python.exe').Path
$env:HF_HOME = "$PWD\data\hf"
$env:HF_HUB_OFFLINE = '1'
$env:TORCH_FORCE_WEIGHTS_ONLY_LOAD = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:MPLCONFIGDIR = (Resolve-Path '..\..\work').Path + '\mpl'
& $py -m pip check
& $py -m splitv.video_vit --device cuda
& $py -m checks.cuda
& $py -m checks.flops
& $py -m checks.ucf_smoke
```

`checks.cuda` uses the included video. `checks.flops` verifies the CPU arithmetic counter separately. `checks.ucf_smoke` reads 16 **training** clips and reports inference memory. For a full file and decode audit run `& $py -m checks.ucf101`. The checks print JSON except for the original upstream command. [Recorded output](EXPERIMENTS.md) explains the counter discrepancy and the limits of these checks.

## Prioritized setup checklist

| Priority | State | Requirement |
| --- | --- | --- |
| 0 | Verified | Local `split-V-cuda` at [origin/phase02](https://github.com/gurshh-rain/split-v/tree/a0ae97a970b5084369d3d729c9d5c121d947d5a1). Preflight used `00d1d7b`. No upstream Python code changed between the two commits. |
| 0 | Verified | Single GPU, native SM120, BF16, CUDA matrix multiplication, torchvision CUDA operator, PyTorch Profiler and CUDA events. |
| 0 | Verified | Python 3.12 environment, all eight requirements, package consistency, wheel hashes and import checks. |
| 0 | Verified | Kinetics weights, CPU and GPU parity, padding isolation, three official splits, all videos decoded. |
| 1 | Verified | Stage A, both learned policy types and raw Mac data. All 92 original files match the backup and [SHA-256 manifest](records/m5-inputs.json). |
| 1 | Verified | Held-out UCF101 and SSv2 partitions, real augmented and centre-cropped batches, all 174 SSv2 class IDs. |
| 2 | Verified | PyTorch efficient attention accepted cumulative clip offsets. [Pre-timing agreement](runs/rtx5070/stage5/parity.json) was 60/60 with zero cross-clip effect. [Broader timing checks](runs/rtx5070/stage5/layout_agreement.csv) found one reproducible class change. |

## Recorded machine and stack

Measured 2026-12-26 on Windows 11 Home x64 build 26300, WDDM. Intel Core i9-14900F, 24 physical cores, 32 threads, 32 GiB installed RAM (two 16 GiB modules). C drive free space was 1.54 TB before setup and about 1.52 TB after. Git 2.56.1.windows.2, uv 0.13.1, Windows tar based on libarchive 3.8.9.

| Item | Local evidence |
| --- | --- |
| NVIDIA GeForce RTX 5070 | 1 GPU, 48 SMs, capability 12.0, 12,227 MiB reported by the driver, 11,007 MiB initially free. Free memory varies with desktop use. |
| Architecture | [NVIDIA's desktop specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/) list Blackwell, 6,144 CUDA cores, 12 GB GDDR7 and fifth-generation Tensor Cores. These are model specifications. The [compute capability](https://developer.nvidia.com/cuda/gpus) also matched the live device. |
| Driver | 610.88. `nvidia-smi` reported CUDA UMD 13.3. The [NVIDIA compatibility table](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html) lists 580 as the CUDA 13.x family floor. |
| Runtime | [PyTorch's matched CUDA 13.2 pair](https://pytorch.org/get-started/previous-versions/#v2141) with explicit `sm_120` code. `torch.version.cuda` is 13.2, cuDNN reports 92400 (9.24.0). The wheel supplies cuBLAS, cuDNN and CUPTI. The driver version and the compiler version are separate measurements. |
| Python | CPython 3.12.15 x64, pip 26.3.1. The machine's existing uv-managed 3.15 interpreter remains separate. |

| Direct requirement | Installed | Direct requirement | Installed |
| --- | --- | --- | --- |
| torch | 2.14.1+cu132 | torchvision | 0.29.1+cu132 |
| timm | 1.0.32 | numpy | 2.5.5 |
| pillow | 13.0.0 | matplotlib | 3.11.2 |
| transformers | 5.27.1 | av | 19.1.0 |

## Rebuild in a fresh workspace

Use the same directory layout with the checkout at `outputs\split-v` and an empty `work` beside `outputs`. The author’s [requirements](requirements.txt) are minimums. The [Windows lock](requirements-win-cu132.txt) fixes the actual 53 non-pip packages and SHA-256 hashes for this platform. For the first installation, the CUDA pair came from the cu132 index, then `pip install -r requirements.txt transformers==5.27.1` resolved the rest. A clean-resolution dry run of the lock matched all installed names and versions. Use the lock for repetition. Keep the local uncommitted additions when copying this workspace.

```powershell
$work = (Resolve-Path '..\..\work').Path
$env:UV_SYSTEM_CERTS = 'true'
$env:UV_PYTHON_INSTALL_DIR = "$work\python"
$env:UV_CACHE_DIR = "$work\uv-cache"
$env:PIP_CACHE_DIR = "$work\pip-cache"
uv venv --python 3.12.15 --seed "$work\venv"
$py = "$work\venv\Scripts\python.exe"
& $py -m pip install 'pip==26.3.1'
& $py -m pip install -r requirements-win-cu132.txt
& $py -m pip check
```

The first uv request failed with `UnknownIssuer`. Using the Windows certificate store succeeded with TLS verification intact. For a new cache only, the following pins the public [VideoMAE source](https://huggingface.co/MCG-NJU/videomae-small-finetuned-kinetics/tree/1bf2b82c809609f5df1ea7648aee577e2e486b63) by verifying the main revision and file digest. Upstream requests the model by name, so the Hub cache also needs its `main` reference. The Windows symlink warning means the cache may use extra disk space.

```powershell
$env:HF_HOME = "$PWD\data\hf"
$env:HF_HUB_OFFLINE = '0'
$env:HF_HUB_DISABLE_XET = '1'
$env:HF_HUB_DOWNLOAD_TIMEOUT = '100'
& $py -c 'from huggingface_hub import snapshot_download; print(snapshot_download("MCG-NJU/videomae-small-finetuned-kinetics", revision="main", allow_patterns=["config.json","preprocessor_config.json","pytorch_model.bin"], max_workers=1))'
if ($LASTEXITCODE -ne 0) { throw 'VideoMAE download failed' }
$cache = "$env:HF_HOME\hub\models--MCG-NJU--videomae-small-finetuned-kinetics"
$rev = (Get-Content -Raw "$cache\refs\main").Trim()
if ($rev -ne '1bf2b82c809609f5df1ea7648aee577e2e486b63') { throw 'Hub main changed. Verify the new revision before proceeding.' }
if ((Get-FileHash "$cache\snapshots\$rev\pytorch_model.bin").Hash -ne 'D69585904FEC7E507BF2EDFBA4A7ABE2B92DEF9AFC76460D1DC14DBBF864BCFC') { throw 'VideoMAE weight mismatch' }
$env:HF_HUB_OFFLINE = '1'
```

## Dataset and extraction

The [official UCF101 source](https://www.crcv.ucf.edu/data/UCF101.php) supplied the [RAR](https://www.crcv.ucf.edu/data/UCF101/UCF101.rar) and [split ZIP](https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip). Both are retained under `data\raw\ucf101`. Their local hashes are in the [run record](records/2026-12-26.json). The video archive is 6,932,971,618 bytes, with 7,193,326,396 bytes of extracted AVI files. Keep data and weights local and out of Git.

On this machine `tar.exe` implements bsdtar, but there is no `bsdtar.exe` by that name. The repository downloader invokes `bsdtar` literally. On a fresh copy, use the verified archives and extract once into an empty data directory as below. Both extracted folders must exist before running upstream loaders, even with `--limit`. The loader only checks directory existence, so a partial extraction needs a full audit.

```powershell
$root = 'data\raw\ucf101'
tar.exe -xf "$root\UCF101TrainTestSplits-RecognitionTask.zip" -C $root
if ($LASTEXITCODE -ne 0) { throw 'Split extraction failed' }
tar.exe -xf "$root\UCF101.rar" -C $root
if ($LASTEXITCODE -ne 0) { throw 'Video extraction failed' }
& $py -m checks.ucf101
```

## Something-Something V2

Keep the [Qualcomm research data](https://www.qualcomm.com/developer/software/something-something-v-2-dataset/downloads) and derived checkpoints local. Review the [research licence](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/jester_something_something_exercise_research_license_final_qti_28jul2022.pdf) before sharing anything derived from this dataset. The [VideoMAE ViT-S checkpoint](https://huggingface.co/MCG-NJU/videomae-small-finetuned-ssv2) is for non-commercial use. Local revision `55947f6dd36aaeff50bcc796a2d93d8e3c0246ad` has weight SHA-256 `e3a1aa3caef3828c9c3bc3240f7d2023d037962c0952db6d702779d05bbe5e09`.

The [intake manifest](records/ssv2.json) lists the two video parts and labels in order. Concatenate the two parts as binary streams before gzip/tar extraction. Extract under `data/raw/ssv2` with videos at `20bn-something-something-v2/<id>.webm` and annotations at `labels/{train,validation,labels}.json`. The decoder uses 16 segments, a 224-pixel short side and no horizontal flip. Training uses random offsets and a random crop. Evaluation uses segment midpoints and a centre crop. The [official implementation](https://github.com/MCG-NJU/VideoMAE/blob/main/ssv2.py) also supports multiple temporal views. This study uses only one.

## HMDB51

The [Serre Lab catalogue](https://serre.lab.brown.edu/hmdb51.html) lists the unstabilized release, three splits and a [MichiganNLP ZIP mirror](https://huggingface.co/datasets/MichiganNLP/hmdb/tree/16eb4625d3bf20255526e1327ee9e2ea32d66c82). The direct Google Drive endpoints returned HTTP 404. The pinned ZIP contains two copies of each split-listed video. [The intake script](checks/hmdb_intake.py) checks duplicate CRCs, downloads a single copy by HTTP byte range, checks file CRCs and decodes every video. Run `& $py -m checks.hmdb_intake` with the data and range cache under `data/raw/hmdb51`. The resulting `frames.json` contains decoded lengths used by the loader. Avoid the stabilized version because removing camera motion would invalidate the subgroup analysis.

The [original split README](https://web.archive.org/web/20240412212432if_/https://serre-lab.clps.brown.edu/wp-content/uploads/2013/10/split_readme.txt) defines 1 as training, 2 as test and 0 as excluded. The [archived Serre Lab metadata table](https://web.archive.org/web/20240722221747/https://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/) defines `cm` as moving and `nm` as static. These are the second of the five tags before the final clip identifier. Parsing from the right prevents words in the source title from being mistaken for labels. The three lists cover 6,766 distinct clips. Brown's catalogue lists 6,849. Use exactly the listed membership and record the difference in all reporting. Each split contains 3,570 fitting clips, 1,530 test clips and 1,666 unused entries. Test membership across splits contains 4,243 unique clips.

## Full SSv2 host scheduling

During the first full SSv2 fit, Windows reported 32 logical processors on the i9-14900F. [GetSystemCpuSetInformation](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-system_cpu_set_information) returned efficiency class 1 at logical indices 0–15 and class 0 at 16–31. Use this mapping only on the measured machine. With eight unconstrained decoder workers already running, constrain only the Python process feeding the GPU to the first 16 logical processors. This is a process-level change for the duration of the fit. It leaves Windows power settings, the worker processes, the CUDA arithmetic and the data stream alone.

To repeat this scheduling choice on this host, run `& .\checks\ssv2_host.ps1 -ControllerId <pid>` in another PowerShell session during `checks.transfer fit`. Use the PID of the local CPython controller under the virtual environment launcher. The helper checks the executable, parent process, command lines and worker count before each change. Inspect [the timestamped log](runs/rtx5070/stage4/full/host_affinity.jsonl). The first two manual changes compare both masks in seed 0. All remaining changes use the helper. CPU scheduling used for the UCF101 CUDA comparisons was unchanged.

## Optional tools

- The initial backend is [native PyTorch SDPA](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html). PyTorch Profiler produced CUDA events. PyAV supplies FFmpeg libraries including libavcodec 63.24.100. The standalone FFmpeg and ffprobe commands were absent from PATH and unnecessary for decoding.
- The [native variable-length API](https://docs.pytorch.org/docs/2.14/nn.attention.varlen.html) imports, but its BF16 call failed here. [xFormers](https://github.com/facebookresearch/xformers/releases) was tested from isolated wheels and rejected the requested block-diagonal workload. See [backend observations](EXPERIMENTS.md#attention-backends).
- [FlashAttention](https://github.com/Dao-AILab/flash-attention) and [Triton](https://github.com/triton-lang/triton#compatibility) had no matching official binary on the queried PyPI index for this Windows environment. No third-party ports were installed.
- No `nvcc`, `nsys`, `ncu`, `ninja`, `cmake` or `cl` command was detected on PATH. No standalone toolkit, profiler suite, C++ toolchain or WSL distribution was installed for this setup. CUDA compilation tools become relevant if a measured problem requires a custom build. No distributed runtime is needed.
