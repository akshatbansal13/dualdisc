"""Datasets for 4x super-resolution.
Training sample k depends only on (seed, k), so every arm and every resume sees the same data."""
import os
from functools import lru_cache

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler

from utils.seed import epoch_permutation, sample_rng

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


#I/O
def read_rgb(path: str) -> np.ndarray:
    """Read an image as uint8 HxWx3 RGB."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """uint8 HWC -> float32 CHW in [0,1]."""
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float().div_(255.0)


def mod_crop(img: np.ndarray, scale: int) -> np.ndarray:
    """Crop bottom/right so H and W are multiples of scale."""
    h, w = img.shape[:2]
    return img[: h - h % scale, : w - w % scale]


def list_images(d: str):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(IMG_EXTS))


def _lr_key(stem: str, scale: int) -> str:
    # DIV2K LR files are named like 0001x4; drop the x4
    suffix = f"x{scale}"
    return stem[: -len(suffix)] if stem.lower().endswith(suffix) else stem


def pair_paths(hr_dir: str, lr_dir: str, scale: int = 4):
    """Match HR and LR files by name. Returns a sorted list of (name, hr_path, lr_path)."""
    hr = {os.path.splitext(os.path.basename(p))[0]: p for p in list_images(hr_dir)}
    lr = {_lr_key(os.path.splitext(os.path.basename(p))[0], scale): p for p in list_images(lr_dir)}
    missing = sorted(set(hr) ^ set(lr))
    if missing:
        raise RuntimeError(f"HR/LR mismatch in {hr_dir} vs {lr_dir}: {missing[:10]}")
    return [(k, hr[k], lr[k]) for k in sorted(hr)]


def align_hr_to_lr(hr: np.ndarray, lr: np.ndarray, scale: int) -> np.ndarray:
    """Crop HR to exactly scale x the LR size; error if the sizes do not fit."""
    H, W = lr.shape[0] * scale, lr.shape[1] * scale
    if not (H <= hr.shape[0] < H + scale and W <= hr.shape[1] < W + scale):
        raise ValueError(f"HR {hr.shape[:2]} inconsistent with LR {lr.shape[:2]} x{scale}")
    return hr[:H, :W]


#training
class _ImageCache:
    """Loads (HR, LR) pairs. With a cache_dir, decoded images are saved once as npy files and then
    memory-mapped, which makes random crops fast."""

    def __init__(self, pairs, scale: int, cache_dir: str = None):
        self.pairs, self.scale, self.cache_dir = pairs, scale, cache_dir
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def _npy(self, name, kind, loader):
        p = os.path.join(self.cache_dir, f"{name}_{kind}.npy")
        if not os.path.exists(p):
            arr = loader()
            tmp = f"{p}.{os.getpid()}.tmp.npy"
            np.save(tmp, arr)
            os.replace(tmp, p)  # atomic, safe with several workers
        return np.load(p, mmap_mode="r")

    def ensure_all(self):
        for i in range(len(self.pairs)):
            self.get(i)

    def get(self, i):
        name, hp, lp = self.pairs[i]
        if not self.cache_dir:
            lr = read_rgb(lp)
            return align_hr_to_lr(read_rgb(hp), lr, self.scale), lr
        lr = self._npy(name, "lr", lambda: read_rgb(lp))
        hr = self._npy(name, "hr", lambda: align_hr_to_lr(read_rgb(hp), read_rgb(lp), self.scale))
        return hr, lr


def augment_pair(lr: np.ndarray, hr: np.ndarray, hflip: bool, vflip: bool, rot90: bool):
    """Apply the same flips / transpose to both images (8 possible combinations)."""
    if hflip:
        lr, hr = lr[:, ::-1], hr[:, ::-1]
    if vflip:
        lr, hr = lr[::-1], hr[::-1]
    if rot90:
        lr, hr = lr.transpose(1, 0, 2), hr.transpose(1, 0, 2)
    return lr, hr


class TrainCropDataset(Dataset):
    def __init__(self, pairs, seed: int, lr_crop: int = 32, scale: int = 4,
                 augment: bool = True, cache_dir: str = None):
        if not pairs:
            raise ValueError("no training images")
        self.pairs, self.seed, self.lc, self.scale, self.augment = pairs, seed, lr_crop, scale, augment
        self.store = _ImageCache(pairs, scale, cache_dir)

    def __len__(self):  # not really used; the sampler gives the indices
        return len(self.pairs)

    @lru_cache(maxsize=4)
    def _perm(self, epoch: int):
        return epoch_permutation(self.seed, epoch, len(self.pairs))

    def sample_spec(self, k: int, lr_hw):
        """Crop position (in LR pixels) and flip flags for sample k. Depends only on (seed, k)."""
        rng = sample_rng(self.seed, k)
        h, w = lr_hw
        if h < self.lc or w < self.lc:
            raise ValueError(f"LR image {h}x{w} smaller than crop {self.lc}")
        y = int(rng.integers(0, h - self.lc + 1))
        x = int(rng.integers(0, w - self.lc + 1))
        flags = (bool(rng.random() < 0.5), bool(rng.random() < 0.5), bool(rng.random() < 0.5))
        return y, x, (flags if self.augment else (False, False, False))

    def image_index(self, k: int) -> int:
        n = len(self.pairs)
        return int(self._perm(k // n)[k % n])

    def __getitem__(self, k: int):
        k = int(k)
        idx = self.image_index(k)
        hr, lr = self.store.get(idx)
        y, x, flags = self.sample_spec(k, lr.shape[:2])
        s, lc = self.scale, self.lc
        lr_c = np.asarray(lr[y:y + lc, x:x + lc])
        hr_c = np.asarray(hr[s * y:s * (y + lc), s * x:s * (x + lc)])  # same region in HR
        lr_c, hr_c = augment_pair(lr_c, hr_c, *flags)
        return {"lr": to_tensor(lr_c), "hr": to_tensor(hr_c), "k": k, "img": idx,
                "origin": torch.tensor([y, x]), "flags": torch.tensor(flags)}


class IterationBatchSampler(Sampler):
    """For each iteration, yields the sample indices [it*B, ..., it*B+B-1]."""

    def __init__(self, batch_size: int, start_iter: int, num_iters: int):
        self.B, self.start, self.n = batch_size, start_iter, num_iters

    def __iter__(self):
        for it in range(self.start, self.start + self.n):
            yield list(range(it * self.B, (it + 1) * self.B))

    def __len__(self):
        return self.n


def train_pairs(cfg: dict, limit: int = None):
    root, p = cfg["paths"]["data_root"], cfg["paths"]
    pairs = pair_paths(os.path.join(root, p["div2k_train_hr"]), os.path.join(root, p["div2k_train_lr"]),
                       cfg["scale"])
    return pairs[:limit] if limit else pairs


def build_train_dataset(cfg: dict, limit: int = None) -> TrainCropDataset:
    d = cfg["data"]
    cache = os.path.join(cfg["paths"]["cache_root"], "div2k_train") if d["use_npy_cache"] else None
    return TrainCropDataset(train_pairs(cfg, limit), seed=cfg["seed"], lr_crop=d["lr_crop"],
                            scale=cfg["scale"], augment=d["augment"], cache_dir=cache)


def make_train_loader(cfg: dict, start_iter: int, num_iters: int, limit: int = None,
                      dataset: TrainCropDataset = None, num_workers: int = None) -> DataLoader:
    """Loader that yields one full batch per iteration (the trainer splits it into microbatches)."""
    d = cfg["data"]
    if d["effective_batch"] % d["microbatch"]:
        raise ValueError("effective_batch must be a multiple of microbatch")
    ds = dataset or build_train_dataset(cfg, limit)
    nw = d["num_workers"] if num_workers is None else num_workers
    return DataLoader(ds, batch_sampler=IterationBatchSampler(d["effective_batch"], start_iter, num_iters),
                      num_workers=nw, pin_memory=torch.cuda.is_available(),
                      persistent_workers=False, prefetch_factor=4 if nw > 0 else None)


#evaluation
class PairedImageDataset(Dataset):
    """Whole images for validation and test. HR is cropped to a multiple of `scale`."""

    def __init__(self, hr_dir: str, lr_dir: str, scale: int = 4):
        self.pairs, self.scale = pair_paths(hr_dir, lr_dir, scale), scale

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        name, hp, lp = self.pairs[i]
        hr, lr = mod_crop(read_rgb(hp), self.scale), read_rgb(lp)
        if hr.shape[:2] != (lr.shape[0] * self.scale, lr.shape[1] * self.scale):
            raise ValueError(f"{name}: HR {hr.shape[:2]} != {self.scale} x LR {lr.shape[:2]}")
        return {"name": name, "lr": to_tensor(lr), "hr": to_tensor(hr)}


def eval_dataset(cfg: dict, which: str) -> PairedImageDataset:
    """which: 'div2k_valid', 'bsd100' or 'urban100'."""
    root, p = cfg["paths"]["data_root"], cfg["paths"]
    return PairedImageDataset(os.path.join(root, p[f"{which}_hr"]), os.path.join(root, p[f"{which}_lr"]),
                              cfg["scale"])
