"""Imagenette loading.

Images are decoded once into uint8 numpy caches so training on a laptop GPU is not
bottlenecked by JPEG decoding:
  train: short side -> 256, center crop 256 (random 224 crop + flip at batch time)
  val:   short side -> 256, center crop 224 (standard ImageNet eval transform)
"""

from __future__ import annotations

import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DATASETS = {  # fast.ai 10-class ImageNet subsets: Imagenette (easy, distinct classes), Imagewoof (10 dog breeds)
    "imagenette": "imagenette2-320",
    "imagewoof": "imagewoof2-320",
}
URL = "https://s3.amazonaws.com/fast-ai-imageclas/{}.tgz"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def ensure_extracted(root: Path, dataset: str) -> Path:
    raw = root / "raw"
    folder = raw / DATASETS[dataset]
    if folder.exists():
        return folder
    raw.mkdir(parents=True, exist_ok=True)
    tgz = raw / f"{DATASETS[dataset]}.tgz"
    if not tgz.exists():
        url = URL.format(DATASETS[dataset])
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, tgz)
    print(f"extracting {tgz}")
    with tarfile.open(tgz) as tf:
        tf.extractall(raw, filter="data")
    return folder


def _load(path: Path, short: int, crop: int) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = short / min(w, h)
    im = im.resize((max(crop, round(w * s)), max(crop, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - crop) // 2, (h - crop) // 2
    return np.asarray(im.crop((left, top, left + crop, top + crop)), dtype=np.uint8)


def build_cache(root: Path, split: str, dataset: str = "imagenette") -> tuple[np.ndarray, np.ndarray]:
    """Returns (images N x H x W x 3 uint8 memmap, labels N int64)."""
    root = Path(root)
    cache = root / "cache" / dataset
    img_f, lab_f = cache / f"{split}_images.npy", cache / f"{split}_labels.npy"
    if img_f.exists() and lab_f.exists():
        return np.load(img_f, mmap_mode="r"), np.load(lab_f)

    folder = ensure_extracted(root, dataset) / split
    classes = sorted(p.name for p in folder.iterdir() if p.is_dir())
    files, labels = [], []
    for ci, c in enumerate(classes):
        for f in sorted((folder / c).iterdir()):
            if f.suffix.lower() in (".jpeg", ".jpg"):
                files.append(f)
                labels.append(ci)
    crop = 256 if split == "train" else 224
    print(f"caching {len(files)} {split} images at {crop}px")
    cache.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(img_f, mode="w+", dtype=np.uint8, shape=(len(files), crop, crop, 3))
    with ThreadPoolExecutor(8) as ex:
        for i, arr in enumerate(ex.map(lambda f: _load(f, 256, crop), files)):
            out[i] = arr
    out.flush()
    np.save(lab_f, np.asarray(labels, dtype=np.int64))
    return np.load(img_f, mmap_mode="r"), np.load(lab_f)


class Batches:
    """Minimal in-memory loader. Yields (normalized float images, labels, raw [0,1] images) on device."""

    def __init__(self, images, labels, batch_size, device, train, seed=0, limit=None):
        # the caches are sorted by class, so a limited subset must be sampled, not sliced
        keep = np.arange(len(labels)) if limit is None else np.sort(
            np.random.default_rng(1234).permutation(len(labels))[: min(limit, len(labels))])
        self.images = np.ascontiguousarray(images[keep]) if limit is not None else np.ascontiguousarray(images)
        self.labels = torch.from_numpy(np.asarray(labels)[keep])
        self.bs, self.device, self.train = batch_size, device, train
        self.rng = np.random.default_rng(seed)
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def __len__(self):
        return (len(self.labels) + self.bs - 1) // self.bs

    def __iter__(self):
        n = len(self.labels)
        order = self.rng.permutation(n) if self.train else np.arange(n)
        for s in range(0, n, self.bs):
            idx = np.sort(order[s : s + self.bs])
            x = self.images[idx]
            if self.train:  # random 224 crop + horizontal flip from the 256 cache
                out = np.empty((len(idx), 224, 224, 3), dtype=np.uint8)
                offs = self.rng.integers(0, x.shape[1] - 224 + 1, size=(len(idx), 2))
                flips = self.rng.random(len(idx)) < 0.5
                for i, (oy, ox) in enumerate(offs):
                    crop = x[i, oy : oy + 224, ox : ox + 224]
                    out[i] = crop[:, ::-1] if flips[i] else crop
                x = out
            raw = torch.from_numpy(x).to(self.device).permute(0, 3, 1, 2).float().div_(255)
            yield (raw - self.mean) / self.std, self.labels[idx].to(self.device), raw
