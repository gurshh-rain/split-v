"""Download one CRC-verified copy of each official HMDB51 video from Brown's listed ZIP mirror."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from .ucf101 import decode_count

REVISION = "16eb4625d3bf20255526e1327ee9e2ea32d66c82"
URL = f"https://huggingface.co/datasets/MichiganNLP/hmdb/resolve/{REVISION}"
ROOT = Path("data/raw/hmdb51")
ANN = ROOT / "testTrainMulti_7030_splits"
ARCHIVE = ROOT / "ranges"
SIZE = 4246812958
END = SIZE - 2097152
SPLIT_HASH = "12df0053bd9d570817edb10d2299030f43646969d5d42ff40200249b45ab2efa"


def get_range(name: str, start: int, end: int) -> bytes:
    """Cache exact byte ranges of the revision-pinned archive, using an exclusive end offset."""
    file: Path = ARCHIVE / f"{name}.{start}-{end}.part"
    if not file.exists():
        command: list[str] = ["curl.exe", "--fail-with-body", "--show-error", "--silent", "--location",
                              "--retry", "4", "--retry-all-errors", "--retry-delay", "3", "--max-time", "240",
                              "--max-filesize", str(end-start), "--range", f"{start}-{end-1}",
                              f"{URL}/hmdb51_org.zip", "-o", str(file.with_suffix(".tmp"))]
        subprocess.run(command, check=True)
        file.with_suffix(".tmp").rename(file)
    data: bytes = file.read_bytes()
    if len(data) != end - start:
        raise OSError(f"Truncated HMDB51 range {file}, received {len(data)} bytes")
    return data


class RangeReader(io.RawIOBase):
    """A seekable connector for a central directory and one cached folder's file entries."""

    def __init__(self, tail: bytes, start: int, block: bytes) -> None:
        super().__init__()
        self.tail: bytes = tail
        self.start: int = start
        self.block: bytes = block
        self.position: int = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = (0, self.position, SIZE)[whence] + offset
        if self.position < 0:
            raise OSError(f"Negative offset {self.position}")
        return self.position

    def readinto(self, buf: bytearray) -> int:
        pos: int = self.position
        if pos >= END:
            chunk: bytes = self.tail[pos-END:pos-END+len(buf)]
        elif self.start <= pos < self.start + len(self.block):
            chunk = self.block[pos-self.start:pos-self.start+len(buf)]
        else:
            raise OSError(f"Requested uncached position {pos} for range {self.start}")
        buf[:len(chunk)] = chunk
        self.position += len(chunk)
        return len(chunk)


def split_files() -> set[str]:
    path: Path = ROOT / "test_train_splits.zip"
    if not path.exists():
        subprocess.run(["curl.exe", "-fSL", "--retry", "4", "--retry-all-errors", "-o", str(path),
                        f"{URL}/test_train_splits.zip"], check=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SPLIT_HASH:
        raise ValueError(f"Invalid HMDB split hash at {path}")
    with zipfile.ZipFile(path) as z:
        z.extractall(ROOT)
    sets: list[set[str]] = []
    for split in (1, 2, 3):
        names: set[str] = set()
        lists: list[Path] = sorted(ANN.glob(f"*_test_split{split}.txt"))
        if len(lists) != 51:
            raise ValueError(f"Incomplete HMDB split {split}")
        for f in lists:
            action: str = f.name.split("_test_split")[0]
            rows: list[list[str]] = [line.rsplit(None, 1) for line in f.read_text().splitlines() if line.strip()]
            tags: list[str] = [tag for _, tag in rows]
            if tags.count("1") != 70 or tags.count("2") != 30 or set(tags) - {"0", "1", "2"}:
                raise ValueError(f"Unexpected membership counts in {f}")
            for video, _ in rows:
                name: str = f"{action}/{video}"
                if name in names or PurePosixPath(video).name != video or not video.endswith(".avi"):
                    raise ValueError(f"Duplicate or invalid member {name}")
                names.add(name)
        sets.append(names)
    if len(sets[0]) != 6766 or not sets[0] == sets[1] == sets[2]:
        raise ValueError("HMDB split inventories differ")
    return sets[0]


def ranges(tail: bytes, expected: set[str]) -> list[tuple[str, int, int, list[str]]]:
    groups: dict[str, list[zipfile.ZipInfo]] = defaultdict(list)
    with zipfile.ZipFile(RangeReader(tail, 0, b"")) as z:
        info: list[zipfile.ZipInfo] = z.infolist()
        following: dict[str, int] = {v.filename: w.header_offset for v, w in zip(info, info[1:])}
        following[info[-1].filename] = z.start_dir
        crcs: dict[str, int] = {v.filename: v.CRC for v in info if v.filename in expected}
        if set(crcs) != expected:
            raise ValueError("Official HMDB members missing in mirror")
        for v in info:
            if v.filename in expected:
                action: str = v.filename.split("/")[0]
                if z.getinfo(f"{action}/{v.filename}").CRC != v.CRC:
                    raise ValueError(f"Duplicate copies disagree at {v.filename}")
                groups[action].append(v)
    return [(key, entries[0].header_offset, following[entries[-1].filename], [v.filename for v in entries])
            for key, entries in groups.items()]


def extract(tail: bytes, group: tuple[str, int, int, list[str]]) -> int:
    name, start, end, members = group
    data: bytes = get_range(name, start, end)
    with zipfile.ZipFile(RangeReader(tail, start, data)) as z:
        for member in members:
            path: Path = ROOT / "videos" / member
            if not path.resolve().is_relative_to((ROOT / "videos").resolve()):
                raise ValueError(f"Invalid path {member}")
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(z.read(member))
            if zlib.crc32(path.read_bytes()) != z.getinfo(member).CRC:
                raise ValueError(f"CRC mismatch at {path}")
    print(json.dumps({"action": name, "verified": len(members), "bytes": len(data)}), flush=True)
    return len(members)


def main() -> None:
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    expected: set[str] = split_files()
    tail: bytes = get_range("directory", END, SIZE)
    groups = ranges(tail, expected)
    with ThreadPoolExecutor(max_workers=2) as workers:
        total: int = sum(workers.map(lambda group: extract(tail, group), groups))
    files: list[Path] = sorted((ROOT / "videos").glob("*/*.avi"))
    if total != len(expected) or len(files) != total:
        raise ValueError(f"Wrong HMDB file count {total}, expected {len(expected)}")
    with ThreadPoolExecutor(max_workers=4) as workers:
        counts: dict[str, int] = {p.stem: n for p, n in zip(files, workers.map(decode_count, files), strict=True)}
    if len(counts) != total:
        raise ValueError("Nonunique HMDB filename stems")
    table: Path = ROOT / "frames.json"
    table.write_text(json.dumps(counts, sort_keys=True, indent=2), encoding="utf-8")
    record: dict = {"revision": REVISION, "source": URL, "splits_sha256": SPLIT_HASH, "video_files": total,
                    "classes": len(groups), "frames": sum(counts.values()), "min": min(counts.values()),
                    "max": max(counts.values()), "length_table_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
                    "verified_ranges": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in sorted(ARCHIVE.glob("*.part"))}}
    with Path("records/hmdb51.json").open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(json.dumps({k: v for k, v in record.items() if k != "verified_ranges"}))


if __name__ == "__main__":
    main()
