"""Audit extracted official lists and decode every video without invoking the downloader."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypedDict

import av


class SplitCounts(TypedDict):
    split: int
    train: int
    test: int
    shared_groups: int


def verify_split(lists: Path, split: int, files: set[str], labels: dict[str, int]) -> SplitCounts:
    train_rows: list[str] = (lists / f"trainlist{split:02}.txt").read_text("ascii").splitlines()
    train: list[str] = []
    for row in train_rows:
        name, label = row.split()
        if labels[name.split("/")[0]] != int(label):
            raise ValueError(f"Wrong class in split {split}, row {row!r}")
        train.append(name)
    test: list[str] = [row.strip() for row in (lists / f"testlist{split:02}.txt").read_text("ascii").splitlines()]
    for paths in (train, test):
        if len(paths) != len(set(paths)) or {p.split("/")[0] for p in paths} != set(labels):
            raise ValueError(f"Duplicate paths or incomplete classes in split {split}")
    combined: set[str] = set(train).union(test)
    if files != combined:
        raise ValueError(f"Split {split} missing {sorted(combined - files)[:5]}, extra {sorted(files - combined)[:5]}")
    shared: set[str] = {p.rsplit("_c", 1)[0] for p in train} & {p.rsplit("_c", 1)[0] for p in test}
    if shared:
        raise ValueError(f"Split {split} has train/test overlap in groups {sorted(shared)[:5]}")
    return {"split": split, "train": len(train), "test": len(test), "shared_groups": len(shared)}


def decode_count(path: Path) -> int:
    with av.open(str(path)) as video:
        stream: av.video.stream.VideoStream = video.streams.video[0]
        stream.cctx.thread_count = 1
        count: int = 0
        for frame in video.decode(stream):
            if frame.is_corrupt or min(frame.width, frame.height) < 1:
                raise ValueError(f"Invalid frame {count} in {path}")
            count += 1
        if not count:
            raise ValueError(f"No video frames in {path}")
        return count


def main() -> None:
    root: Path = Path("data/raw/ucf101")
    lists: Path = root / "ucfTrainTestlist"
    videos: Path = root / "UCF-101"
    rows: list[str] = (lists / "classInd.txt").read_text("ascii").splitlines()
    labels: dict[str, int] = {name: int(idx) for idx, name in (row.split() for row in rows)}
    if list(labels.values()) != list(range(1, 102)):
        raise ValueError("Expected official class indices 1 to 101 in order")
    paths: list[Path] = sorted(videos.glob("*/*.avi"))
    files: set[str] = {p.relative_to(videos).as_posix() for p in paths}
    if len(files) != 13320:
        raise ValueError(f"Expected 13,320 UCF101 videos, found {len(files)} in {videos}")
    splits: list[SplitCounts] = [verify_split(lists, i, files, labels) for i in (1, 2, 3)]
    with ThreadPoolExecutor(max_workers=4) as workers:
        counts: list[int] = list(workers.map(decode_count, paths))
    print(json.dumps({"classes": len(labels), "splits": splits, "decoded_videos": len(counts),
                      "decoded_frames": sum(counts), "min_frames": min(counts), "max_frames": max(counts)}))


if __name__ == "__main__":
    main()
