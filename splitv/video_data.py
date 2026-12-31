"""UCF101 clips for Phase 2+.

Videos are decoded on the fly with PyAV in DataLoader workers (UCF101 is 320 x 240 xvid, so decoding is cheap
next to a 1568-token forward pass). One clip = 16 frames at a fixed stride (default 4, as VideoMAE's K400
recipe, i.e. 6.25 fps at UCF101's 25 fps; shorter videos are sampled uniformly instead).
  train: random temporal offset, random 224 x 224 crop of the 240 px frame, horizontal flip
  test:  the centre clip, centre 224 x 224 crop (single view, so accuracy sits below multi-view numbers)
Frames are not resized (UCF101 is 240 px high), so train and test see objects at the same scale.

The official split lists are used (split 1 by default: 9,537 train / 3,783 test clips, 101 classes).
"""

from __future__ import annotations

import json
import subprocess
import urllib.request
from pathlib import Path

import av
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import IMAGENET_MEAN, IMAGENET_STD

URLS = {"UCF101.rar": "https://www.crcv.ucf.edu/data/UCF101/UCF101.rar",
        "UCF101TrainTestSplits-RecognitionTask.zip":
            "https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip"}


def ensure_ucf101(root: Path) -> Path:
    """Download (about 6.9 GB) and extract UCF101 into <root>/raw/ucf101 if needed. Extraction uses bsdtar
    (built into macOS; `apt install libarchive-tools` on Linux), which reads the RAR archive."""
    folder = Path(root) / "raw" / "ucf101"
    if (folder / "UCF-101").exists() and (folder / "ucfTrainTestlist").exists():
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        if not (folder / name).exists():
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, folder / name)
        print(f"extracting {name}")
        subprocess.run(["bsdtar", "-xf", name], cwd=folder, check=True)
    return folder


def ucf101_items(root: Path, split: int = 1, train: bool = True) -> tuple[list[tuple[str, int]], list[str]]:
    """Returns ([(video path, class index)], class names) for an official split."""
    folder = ensure_ucf101(root)
    lists = folder / "ucfTrainTestlist"
    classes = [line.split()[1] for line in (lists / "classInd.txt").read_text().split("\n") if line.strip()]
    index = {c: i for i, c in enumerate(classes)}
    name = f"{'train' if train else 'test'}list0{split}.txt"
    items = []
    for line in (lists / name).read_text().split("\n"):
        if line.strip():
            rel = line.split()[0]
            items.append((str(folder / "UCF-101" / rel), index[rel.split("/")[0]]))
    return items, classes


def clip_indices(n: int, num_frames: int, stride: int, train: bool, rng) -> np.ndarray:
    span = (num_frames - 1) * stride + 1
    if n >= span:
        start = int(rng.integers(0, n - span + 1)) if train else (n - span) // 2
        return start + np.arange(num_frames) * stride
    return np.linspace(0, n - 1, num_frames).round().astype(int)


def read_frames(path: str, indices: np.ndarray, short: int = 240) -> np.ndarray:
    """Decode the frames at `indices` (sorted) as (T, H, W, 3) uint8, short side resized to `short` if needed."""
    with av.open(path) as container:
        stream = container.streams.video[0]
        wanted = set(indices.tolist())
        last = int(indices[-1])
        got, prev = {}, None
        for i, frame in enumerate(container.decode(stream)):
            if i in wanted:
                w, h = frame.width, frame.height
                if min(w, h) != short:
                    s = short / min(w, h)
                    frame = frame.reformat(width=round(w * s), height=round(h * s))
                got[i] = frame.to_ndarray(format="rgb24")
            if i >= last:
                break
        # a header can over-count frames: repeat the last decoded one for anything missing
        out = []
        for i in indices.tolist():
            prev = got.get(i, prev)
            out.append(prev)
        assert out[0] is not None, f"no frames decoded from {path}"
        out = [o if o is not None else out[0] for o in out]
    return np.stack(out)


def frame_count(path: str) -> int:
    with av.open(path) as container:
        n = container.streams.video[0].frames
        if n > 0:
            return n
        return sum(1 for _ in container.decode(video=0))


def training_lengths() -> dict[str, int]:
    """Use measured frame counts for the official split 1 videos with inaccurate AVI headers."""
    path: Path = Path(__file__).resolve().parents[1] / "records/ucf101-train-lengths.json"
    data: dict = json.loads(path.read_text("utf-8"))
    if data["clips"] != 9537 or data["decoded_frames"] != 1786081:
        raise ValueError(f"Invalid UCF101 frame count audit in {path}")
    return {key: value["decoded"] for key, value in data["mismatches"].items()}


class AVIClips(Dataset):
    """UCF101 and HMDB51 share the same sampling and resize protocol."""

    def __init__(self, items: list[tuple[str, int]], train: bool, num_frames: int, stride: int, crop: int,
                 lengths: dict[str, int]) -> None:
        self.items, self.train = items, train
        self.num_frames, self.stride, self.crop = num_frames, stride, crop
        self.lengths = lengths
        self._rng = None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        if self._rng is None:  # one stateful generator per worker, so augmentations differ every epoch
            self._rng = np.random.default_rng(torch.initial_seed() % 2**63)
        path, label = self.items[i]
        key = Path(path).stem
        length = self.lengths[key] if key in self.lengths else frame_count(path)
        idx = clip_indices(length, self.num_frames, self.stride, self.train, self._rng)
        x = read_frames(path, idx)
        h, w = x.shape[1:3]
        c = self.crop
        if self.train:
            top, left = int(self._rng.integers(0, h - c + 1)), int(self._rng.integers(0, w - c + 1))
            x = x[:, top:top + c, left:left + c]
            if self._rng.random() < 0.5:
                x = x[:, :, ::-1]
        else:
            top, left = (h - c) // 2, (w - c) // 2
            x = x[:, top:top + c, left:left + c]
        return torch.from_numpy(np.ascontiguousarray(x)), label


class UCF101Clips(AVIClips):
    def __init__(self, items, train, num_frames=16, stride=4, crop=224):
        super().__init__(items, train, num_frames, stride, crop, training_lengths() if train else {})


def _worker_init(_):
    torch.set_num_threads(1)


def ucf101_loader(root, train, batch_size, num_workers=8, split=1, stride=4, limit=None, seed=0):
    """DataLoader over UCF101 clips. `limit` takes a seeded random subset (the lists are sorted by class)."""
    items, _ = ucf101_items(Path(root), split, train)
    if limit is not None and limit < len(items):
        keep = np.sort(np.random.default_rng(1234).permutation(len(items))[:limit])
        items = [items[i] for i in keep]
    return DataLoader(UCF101Clips(items, train, stride=stride), batch_size=batch_size, shuffle=train,
                      num_workers=num_workers, persistent_workers=num_workers > 0, drop_last=train,
                      prefetch_factor=4 if num_workers > 0 else None, worker_init_fn=_worker_init,
                      generator=torch.Generator().manual_seed(seed))


class Normalizer:
    """uint8 (B, T, H, W, 3) clips -> ImageNet-normalised (B, T, 3, H, W) float and raw [0, 1] on the device."""

    def __init__(self, device):
        self.device = device
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 1, 3, 1, 1)

    def __call__(self, clips):
        raw = clips.to(self.device, non_blocking=True).permute(0, 1, 4, 2, 3).float().div_(255)
        return (raw - self.mean) / self.std, raw
