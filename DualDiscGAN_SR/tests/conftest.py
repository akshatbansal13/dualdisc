import csv
import hashlib
import os
import shutil
import sys
import types

import numpy as np
import pytest
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from utils.run_info import load_config  # noqa: E402

REPO_RESULTS = os.path.join(REPO, "results")


def _results_listing():
    out = []
    for dp, _, fs in os.walk(REPO_RESULTS):
        for f in fs:
            p = os.path.join(dp, f)
            out.append((os.path.relpath(p, REPO_RESULTS).replace(os.sep, "/"), os.path.getsize(p)))
    return sorted(out)


@pytest.fixture(autouse=True)
def _results_folder_unchanged():
    """Check that no test changes the repository's results/ folder."""
    before = _results_listing()
    yield
    assert _results_listing() == before, "a test changed the repository's results/ folder"


def box_down(hr: np.ndarray, s: int) -> np.ndarray:
    """Average each s x s block (used to make test LR images)."""
    h, w = hr.shape[0] // s * s, hr.shape[1] // s * s
    return hr[:h, :w].astype(np.float64).reshape(h // s, s, w // s, s, 3).mean(axis=(1, 3))


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory):
    """A small fake DIV2K folder with 6 random images. HR sizes are not multiples of 4 (to test
    cropping). LR is the exact 4x4 block mean of HR, so alignment can be checked exactly."""
    root = tmp_path_factory.mktemp("data")
    hr_dir = root / "DIV2K/DIV2K_train_HR"
    lr_dir = root / "DIV2K/DIV2K_train_LR_bicubic/X4"
    hr_dir.mkdir(parents=True)
    lr_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    sizes = [(203, 157), (160, 160), (131, 250), (144, 199), (175, 175), (300, 133)]
    for i, (h, w) in enumerate(sizes):
        # adjust each 4x4 block so its mean is a whole number
        hr = rng.integers(0, 256, size=(h, w, 3)).astype(np.uint8)
        h4, w4 = h // 4 * 4, w // 4 * 4
        blk = hr[:h4, :w4].reshape(h4 // 4, 4, w4 // 4, 4, 3).astype(np.int64)
        fix = (blk.sum(axis=(1, 3)) % 16)  # remove the remainder from the top-left pixel
        tl = blk[:, 0, :, 0, :] - fix
        neg = tl < 0
        tl[neg] += 16  # if that goes negative, add 16
        blk[:, 0, :, 0, :] = tl
        hr[:h4, :w4] = blk.reshape(h4, w4, 3).astype(np.uint8)
        lr = box_down(hr, 4)
        assert np.allclose(lr, np.round(lr))
        Image.fromarray(hr).save(hr_dir / f"{i + 1:04d}.png")
        Image.fromarray(lr.astype(np.uint8)).save(lr_dir / f"{i + 1:04d}x4.png")
    return root


@pytest.fixture
def cfg(synth_root, tmp_path):
    c = load_config(os.path.join(REPO, "configs/default.yaml"))
    c["paths"]["data_root"] = str(synth_root)
    c["paths"]["cache_root"] = str(tmp_path / "npy")
    c["data"]["num_workers"] = 0
    c["data"]["effective_batch"] = 8
    c["data"]["microbatch"] = 4
    return c


# training run helpers
def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def write_manifest(root):
    rows = []
    for dp, _, fs in os.walk(os.path.join(root, "DIV2K")):
        for f in sorted(fs):
            p = os.path.join(dp, f)
            rows.append({"path": os.path.relpath(p, root).replace(os.sep, "/"), "size": os.path.getsize(p),
                         "sha256": sha(p)})
    with open(os.path.join(root, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "size", "sha256"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["path"]))


@pytest.fixture
def env(cfg, tmp_path, synth_root):
    """A private copy of the fake data (with a validation set and manifest) and a tiny config."""
    import torch
    from models import build_generator
    root = tmp_path / "data"
    shutil.copytree(synth_root / "DIV2K", root / "DIV2K")
    shutil.copytree(root / "DIV2K/DIV2K_train_HR", root / "DIV2K/DIV2K_valid_HR")
    shutil.copytree(root / "DIV2K/DIV2K_train_LR_bicubic", root / "DIV2K/DIV2K_valid_LR_bicubic")
    write_manifest(root)
    c = cfg
    c["paths"]["data_root"] = str(root)
    c["paths"]["cache_root"] = str(tmp_path / "npy")
    c["generator"].update(nf=8, nb=1, gc=4)
    c["data"].update(effective_batch=2, microbatch=2, lr_crop=16, hr_crop=64)
    c["optim"]["amp"] = False
    stats = tmp_path / "spectral_stats.json"
    shutil.copy(os.path.join(REPO, "configs/spectral_stats.json"), stats)
    c["spectral_map"]["stats_file"] = str(stats)
    c["loss"]["spectral_ramp_iters"] = 1
    c["train"].update(ckpt_every=1, val_every=0, log_every=1, val_limit=2, stage1_iters=2)
    init = tmp_path / "tiny_init.pth"
    torch.manual_seed(0)
    torch.save(build_generator(c).state_dict(), init)
    c["generator"]["init_checkpoint"] = str(init)
    c["generator"]["init_sha256"] = sha(init)
    return types.SimpleNamespace(cfg=c, root=root, tmp=tmp_path)


def args(run_dir, stage=1, arm="baseline", iters=4, resume=None, snapshot=None, limit=4, stage1_iters=None,
         mode="test", recovery=False):
    """Arguments for train.train(). mode="test" because the tiny test config is not an approved one
    (the approval check itself is tested in tests/test_settings.py)."""
    return types.SimpleNamespace(run_dir=str(run_dir), stage=stage, arm=arm, iters=iters, resume=resume,
                                 snapshot=snapshot, limit_images=limit, stage1_iters=stage1_iters, mode=mode,
                                 recovery=recovery)


class Disconnect(Exception):
    pass


def crash_at(monkeypatch, call_no):
    """Make the call_no-th training step fail, like a lost connection."""
    import training_step as trainer_mod
    orig = trainer_mod.Trainer.train_step
    n = {"calls": 0}

    def step(self, *a, **k):
        n["calls"] += 1
        if n["calls"] == call_no:
            raise Disconnect("simulated disconnect")
        return orig(self, *a, **k)

    monkeypatch.setattr(trainer_mod.Trainer, "train_step", step)
    return lambda: monkeypatch.setattr(trainer_mod.Trainer, "train_step", orig)


def interrupted_run(env, monkeypatch, run_dir, **kw):
    """A 4-iteration run that stops after 2 iterations (checkpoints at 1 and 2)."""
    import train as train_mod
    restore = crash_at(monkeypatch, 3)
    with pytest.raises(Disconnect):
        train_mod.train(args(run_dir, **kw), env.cfg)
    restore()
    assert not os.path.exists(os.path.join(run_dir, "final.pt"))
    return run_dir


def refused(env, run_dir, match, cfg=None, **kw):
    import run_protection.run_fingerprint as ident_mod
    import train as train_mod
    kw.setdefault("resume", "auto")
    with pytest.raises((SystemExit, ident_mod.IdentityError), match=match) as e:
        train_mod.train(args(run_dir, **kw), cfg or env.cfg)
    print(f"\nREFUSED [{type(e.value).__name__}]: {e.value}")     # shown with pytest -s
    return str(e.value)


def modify_png(path):
    """Change one pixel of an image file."""
    a = np.array(Image.open(path))
    a[0, 0, 0] ^= 1
    Image.fromarray(a).save(path)
