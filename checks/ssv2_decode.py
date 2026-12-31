"""Check the extracted WebM archive offline on a single CPU thread. No labels or model are loaded."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from .ucf101 import decode_count


def main() -> None:
    folder: Path = Path("data/raw/ssv2/20bn-something-something-v2")
    paths: list[Path] = sorted(folder.glob("*.webm"))
    record: Path = Path("records/ssv2-decode.json")
    ledger: Path = folder.parent / "decode.csv"
    if record.exists():
        raise FileExistsError(record)
    if len(paths) != 220847:
        raise ValueError(f"Expected the complete 220,847-file WebM archive at {folder}, found {len(paths)}")
    counts: list[int] = []
    if ledger.exists():
        with ledger.open("r", encoding="utf-8", newline="") as history:
            for i, (name, size, modified, frames) in enumerate(csv.reader(history)):
                stat = paths[i].stat()
                if (name, int(size), int(modified)) != (paths[i].name, stat.st_size, stat.st_mtime_ns) or int(frames) < 1:
                    raise ValueError(f"Archive no longer matches line {i + 1} of {ledger} at {paths[i]}")
                counts.append(int(frames))
    with ledger.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        for path in paths[len(counts):]:
            stat = path.stat()
            frames: int = decode_count(path)
            writer.writerow([path.name, stat.st_size, stat.st_mtime_ns, frames])
            counts.append(frames)
            if len(counts) % 5000 == 0:
                stream.flush()
                print(json.dumps({"decoded": len(counts), "total": len(paths)}), flush=True)
    with ledger.open("rb") as archive:
        sha256: str = hashlib.file_digest(archive, "sha256").hexdigest()
    result: dict[str, int | str] = {"files": len(counts), "frames": sum(counts), "min_frames": min(counts),
                                    "max_frames": max(counts), "ledger_sha256": sha256}
    with record.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
