"""Record file-count and size verification, without loading or modifying any extracted asset."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile


def main() -> None:
    src = Path.home() / "Downloads/isaac-sim-standalone-6.3.0-windows-x86_64.zip"
    root = Path("C:/isaacsim")
    with ZipFile(src) as zipfile:
        expected = {info.filename.casefold(): info.file_size for info in zipfile.infolist() if not info.is_dir()}
    observed: dict[str, int] = {}
    for folder, _, files in os.walk(root):
        base = Path(folder)
        for name in files:
            p = base / name
            observed[p.relative_to(root).as_posix().casefold()] = p.stat().st_size
    missing = sorted(expected.keys() - observed.keys())
    changed = [key for key in expected.keys() & observed.keys() if expected[key] != observed[key]]
    tasklist = subprocess.check_output(["tasklist", "/FO", "CSV", "/NH"], encoding="utf-8", errors="replace")
    active = [line.split(",")[0] for line in tasklist.lower().splitlines()
              if line.startswith(('"cuda_13.5', '"setup.exe"', '"msiexec.exe"', '"7z.exe"'))]
    status = {"time": datetime.now().astimezone().isoformat(), "archive": src.name, "entries": len(expected),
              "bytes": sum(expected.values()), "installed_files": len(observed), "missing": len(missing),
              "incomplete": len(changed), "installers": active}
    print(json.dumps(status))
    if missing or changed or active:
        raise RuntimeError(f"Check background work, missing {missing[:2]}, size mismatch {changed[:2]}, setup {active}")
    path = Path("runs/rtx5070/parallel/extraction_check.json")
    with path.open("x", encoding="utf-8") as f:
        json.dump(status, f, indent=2)


if __name__ == "__main__":
    main()
