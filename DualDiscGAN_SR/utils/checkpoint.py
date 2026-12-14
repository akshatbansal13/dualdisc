"""Safe checkpoint saving (temp file + rename) and loading (weights only)."""
import glob
import hashlib
import os
import re
import tempfile
from typing import Optional

import torch

CKPT_PATTERN = re.compile(r"iter_(\d+)\.pt$")


class CheckpointLoadError(RuntimeError):
    """The checkpoint is unreadable, damaged or not plain data."""


def atomic_save(obj, path: str) -> str:
    path = os.path.abspath(path)
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".pt", dir=d)
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        try:  # make sure the rename is saved to disk
            dfd = os.open(d, os.O_RDONLY)
            os.fsync(dfd)
            os.close(dfd)
        except OSError:
            pass
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return path


def load_checkpoint(path: str, map_location="cpu"):
    """Load a checkpoint with weights_only=True; raises CheckpointLoadError on failure."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception as e:
        raise CheckpointLoadError(f"{path} cannot be loaded as a plain checkpoint (weights_only=True): "
                                  f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}") from e


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def ckpt_path(run_dir: str, iteration: int) -> str:
    return os.path.join(run_dir, "checkpoints", f"iter_{iteration:07d}.pt")


def find_latest(run_dir: str) -> Optional[str]:
    """Path of the newest iter_XXXXXXX.pt checkpoint, or None."""
    best, best_it = None, -1
    for p in glob.glob(os.path.join(run_dir, "checkpoints", "iter_*.pt")):
        m = CKPT_PATTERN.search(os.path.basename(p))
        if m and int(m.group(1)) > best_it:
            best, best_it = p, int(m.group(1))
    return best


def save_training_state(run_dir: str, iteration: int, state: dict, keep_last: int = 2) -> str:
    """Save a checkpoint and delete older ones (keeps the last keep_last)."""
    path = atomic_save({"iteration": iteration, **state}, ckpt_path(run_dir, iteration))
    ckpts = sorted(glob.glob(os.path.join(run_dir, "checkpoints", "iter_*.pt")))
    for old in ckpts[:-keep_last] if keep_last > 0 else []:
        os.remove(old)
    return path


def resolve_resume(run_dir: str, resume) -> Optional[str]:
    """--resume: None/False = new run; 'auto'/True = latest checkpoint; otherwise a file path."""
    if not resume:
        return None
    if resume is True or resume == "auto":
        return find_latest(run_dir)
    if not os.path.isfile(resume):
        raise FileNotFoundError(resume)
    return resume
