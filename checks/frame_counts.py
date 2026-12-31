"""Record true decoded UCF101 lengths for temporal sampling on the fitting split."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av

from .ucf101 import decode_count


def inspect(path: Path) -> tuple[str, int, int]:
    with av.open(str(path)) as video:
        declared: int = video.streams.video[0].frames
    return path.stem, declared, decode_count(path)


def main() -> None:
    root = Path("data/raw/ucf101")
    names: list[str] = (root / "ucfTrainTestlist/trainlist01.txt").read_text("ascii").splitlines()
    paths: list[Path] = [root / "UCF-101" / row.split()[0] for row in names]
    if len({p.stem for p in paths}) != 9537:
        raise ValueError("Expected all UCF101 split 1 training clips")
    with ThreadPoolExecutor(max_workers=8) as workers:
        counts: list[tuple[str, int, int]] = list(workers.map(inspect, paths))
    mismatches: dict[str, dict[str, int]] = {key: {"declared": n, "decoded": m} for key, n, m in counts if m != n}
    result: dict = {"clips": len(counts), "decoded_frames": sum(m for _, _, m in counts),
                    "mismatches": mismatches}
    path = Path("records/ucf101-train-lengths.json")
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"count": len(counts), "mismatches": len(mismatches),
                      "risk": [k for k, v in mismatches.items() if v["declared"] - v["decoded"] >= 61]}))


if __name__ == "__main__":
    main()
