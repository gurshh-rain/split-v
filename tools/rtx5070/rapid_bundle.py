"""Check the final experiment and package only the measurements, research code and selector weights."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path("runs/rtx5070")
RAW = ROOT / "rapid"
OUT = Path("../rapid_study")
ZIP = OUT.parent / "SPLIT_V_Policy_Optimization_5070.zip"


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def check_outputs() -> None:
    for name,n in (("comparison",378),("accuracy",1260),("paired",3240),("trials",6048),
                   ("trial_load",6048),("timing",2835),("timed_accuracy",972),("batch_drift",2016),
                   ("verified_masks",576),("all_targets",108),("supplemental",112),("sensitivity",378),
                   ("historical_accuracy",3),("historical_timing",42)):
        with (OUT/f"{name}.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
            if len(rows)!=n:
                raise ValueError(f"Unexpected {name} table, {len(rows)} vs {n}")
    for doc in OUT.glob("*.md"):
        for link in re.findall(r"\]\(([^)]+)\)",doc.read_text(encoding="utf8")):
            if not (OUT/link).exists():
                raise FileNotFoundError(link)
    for glob,n in (("*/seed?/timing/*.json",6048),("*/seed?/actions/*.npz",2016),
                   ("*/seed?/accuracy.npz",15),("*/seed?/student.pt",15),("*/seed?/locked.json",15),
                   ("*/seed?/timing_pairs.csv",15),("sensitivity/*/seed?/timing/*.json",112)):
        if len(list(RAW.glob(glob)))!=n:
            raise ValueError(f"Missing {glob} in the run tree")
    for source,key in read(RAW/"sources.json").items():
        if sha(Path(source))!=key:
            raise ValueError(f"Changed source {source}")
    for path in RAW.glob("*/seed?/locked.json"):
        for source,key in read(path)["sha256"].items():
            if sha(Path(source))!=key:
                raise ValueError(f"Altered training input {source}")
        folder = path.parent
        if sha(folder/"accuracy.npz")!=read(folder/"test.json")["peak"][-1]["sha256"]:
            raise ValueError(f"Changed predictions at {folder}")


def evidence() -> dict[str,Path]:
    if any(OUT.glob("*.tmp")) or any(RAW.rglob("*.tmp")):
        raise ValueError("Unfinished writes detected")
    files = {f"rapid_study/{p.name}":p for p in OUT.iterdir() if p.is_file() and p.name!="sha256.txt"}
    raw = [p for p in RAW.rglob("*") if p.is_file() and p.suffix!=".stop"]
    for name in ("checks","splitv","records"):
        raw.extend(p for p in Path(name).iterdir() if p.is_file() and p.suffix in (".py",".ps1",".json"))
    raw.extend([Path("LICENSE"),Path("requirements-win-cu132.txt")])
    for name in ("accuracy.npz","locked.json","memoryless.pt","memoryless.json","students.pt"):
        raw.extend((ROOT/"lean").glob(f"*/seed?/{name}"))
    for path in (ROOT/"lean").glob("ucf101/seed?/locked.json"):
        raw.extend(Path(p) for p in read(path)["sha256"] if p.endswith(".pt") and not p.endswith("backbone.pt"))
    raw.extend([ROOT/"lean/verified.json",ROOT/"lean/design.json",ROOT/"lean/sources.json"])
    for case in ("stage4/full","hmdb51/split1","hmdb51/split2","hmdb51/split3"):
        raw.extend([ROOT/case/"locked.json",ROOT/case/"joint.npz",*(ROOT/case).glob("fit_s?.json")])
    raw.extend([ROOT/"stage3/final/joint.npz",ROOT/"stage5/common_clip_trials.csv",ROOT/"stage5/timing_ids.csv",
                ROOT/"stage4/full/analysis_lock.json",ROOT/"hmdb51/analysis_lock.json",
                ROOT/"features/accuracy.npz",ROOT/"parallel/accuracy.npz",ROOT/"parallel/identity.csv",
                ROOT/"parallel/identity.json",Path("runs/phase2_ucf101/eval_phase6_ablation.json")])
    meta = [p for step in ("fit","test","matched") for p in RAW.glob(f"*/seed?/{step}.json")]
    if len(meta)!=45:
        raise ValueError("Expected 45 core manifests")
    meta.extend(RAW/f"gate_{case}.json" for case in ("ucf101","hmdb51_1","ssv2"))
    meta.append(RAW/"probe1.json")
    meta.append(RAW/"supplement.json")
    for path in meta:
        job = read(path)
        if job["exit_code"]!=0 or not job["device"]["samples"]:
            raise ValueError(f"Incomplete run {path}")
        for name,key in job["source_sha256"].items():
            if sha(Path(name))!=key:
                snapshot = ROOT/"sources"/(key+Path(name).suffix)
                if sha(snapshot)!=key:
                    raise ValueError(f"Missing historical source for {name}")
                raw.append(snapshot)
    files.update({f"split-v/{p.as_posix()}":p for p in raw})
    files.update({f"work/{p.name}":p for p in Path("../../work").glob("rapid_*") if p.suffix in (".ps1",".py")})
    return files


def main() -> None:
    check_outputs()
    files = evidence()
    hashes = {k:sha(p) for k,p in sorted(files.items())}
    manifest = OUT/"sha256.txt"
    manifest.write_text("".join(f"{v}  {k}\n" for k,v in hashes.items()),encoding="utf-8")
    tmp = ZIP.with_suffix(".partial")
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=4) as z:
        z.write(manifest,"sha256.txt")
        for k,p in sorted(files.items()):
            z.write(p,k)
    with ZipFile(tmp) as z:
        if len(z.namelist())!=len(files)+1 or z.read("sha256.txt")!=manifest.read_bytes():
            raise ValueError("Archive manifest mismatch")
        for k,v in hashes.items():
            if hashlib.sha256(z.read(k)).hexdigest()!=v:
                raise ValueError(f"Changed archive member {k}")
    tmp.replace(ZIP)
    print(json.dumps({"members":len(files)+1,"bytes":ZIP.stat().st_size,"sha256":sha(ZIP)}))


if __name__=="__main__":
    main()
