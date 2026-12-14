"""Run identity: hashes of everything that affects results (config, data, code, weights, versions).
Saved in every checkpoint; --resume is refused if anything changed."""
import csv
import hashlib
import json
import os
import platform

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IDENTITY_VERSION = 3
NOT_COMPARED = ("report",)   # saved for information only

# Config keys that never affect results.
OPERATIONAL = {"paths": None, "data": ["num_workers"]}
# File path keys: the file content is hashed instead of the path.
PATH_KEYS = {"generator": ["init_checkpoint", "external_esrgan"], "spectral_map": ["stats_file"]}


class IdentityError(RuntimeError):
    pass


# hashing helpers
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


_BIG_FILE_MEMO = {}


def sha256_reference_file(path):
    """Hash a large weight file once per process (cached by path, size and time)."""
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns, st.st_ino)
    if key not in _BIG_FILE_MEMO:
        _BIG_FILE_MEMO[key] = sha256_file(path)
    return _BIG_FILE_MEMO[key]


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _copy(obj):
    return json.loads(json.dumps(obj))


def result_config(cfg):
    """The config without paths and other keys that do not affect results."""
    c = _copy(cfg)
    c.pop("paths", None)
    for k in OPERATIONAL["data"]:
        c.get("data", {}).pop(k, None)
    for section, keys in PATH_KEYS.items():
        for k in keys:
            c.get(section, {}).pop(k, None)
    return c


#  components
def model_component(cfg, stage, with_validation):
    from torchvision.models import AlexNet_Weights, VGG19_Weights
    import lpips
    from utils.pretrained_weights import ALEXNET, VGG19, check_sha256, hub_path
    # download VGG-19 / AlexNet weights if missing and check their hashes
    check_sha256(hub_path(VGG19), VGG19)
    if with_validation:
        check_sha256(hub_path(ALEXNET), ALEXNET)
    hub = os.path.join(torch.hub.get_dir(), "checkpoints")
    arch = {k: result_config(cfg).get(k) for k in ("generator", "disc_spatial", "disc_spectral", "spectral_map")}
    arch["vgg_layer"] = cfg["loss"]["vgg_layer"]
    out = {"arch_sha256": sha256_json(arch),
           "init_checkpoint_sha256": sha256_file(cfg["generator"]["init_checkpoint"]) if stage == 1 else None,
           "spectral_stats_sha256": sha256_file(cfg["spectral_map"]["stats_file"]),
           "vgg19_weights_sha256": sha256_reference_file(
               os.path.join(hub, os.path.basename(VGG19_Weights.IMAGENET1K_V1.url))),
           "lpips_alexnet_sha256": None, "lpips_linear_sha256": None}
    if with_validation:
        out["lpips_alexnet_sha256"] = sha256_reference_file(
            os.path.join(hub, os.path.basename(AlexNet_Weights.IMAGENET1K_V1.url)))
        out["lpips_linear_sha256"] = sha256_file(
            os.path.join(os.path.dirname(lpips.__file__), "weights", "v0.1", f"{cfg['eval']['lpips_net']}.pth"))
    return out


def read_manifest(data_root):
    path = os.path.join(data_root, "manifest.csv")
    if not os.path.exists(path):
        raise IdentityError(f"{path} missing: stage the data (scripts/download.sh data, or scripts/prepare_data.py --manifest-only)")
    with open(path) as f:
        return {r["path"]: r for r in csv.DictReader(f)}


def data_component(data_root, train_pairs, val_pairs, cache_files):
    """Hash all training / validation images and cache files.
    Every image must be in data/manifest.csv with a matching hash."""
    manifest = read_manifest(data_root)
    rows = {}

    def image(path):
        h = sha256_file(path)
        rel = os.path.relpath(os.path.abspath(path), os.path.abspath(data_root)).replace(os.sep, "/")
        row = manifest.get(rel)
        if row is None:
            raise IdentityError(f"{rel} is not in data/manifest.csv")
        if row["sha256"] != h:
            raise IdentityError(f"{rel}: content SHA-256 {h[:12]}... != manifest {row['sha256'][:12]}...")
        rows[rel] = row
        return h

    train = {n: {"hr": image(hp), "lr": image(lp)} for n, hp, lp in train_pairs}
    val = {n: {"hr": image(hp), "lr": image(lp)} for n, hp, lp in val_pairs}
    cache = None
    if cache_files is not None:
        cache = {n: {os.path.basename(p): sha256_file(p) for p in paths} for n, paths in cache_files.items()}
    return {"train_files": train, "train_files_sha256": sha256_json(train),
            "train_cache": cache, "train_cache_sha256": sha256_json(cache),
            "val_files": val, "val_files_sha256": sha256_json(val),
            "manifest_rows_sha256": sha256_json([rows[k] for k in sorted(rows)])}


# Source files train.py runs. Add any new module train.py imports here by hand.
CODE_FILES = ("data.py", "evaluate.py", "losses.py", "metrics.py", "models.py", "run_protection/__init__.py",
              "run_protection/approved_settings.py", "run_protection/run_fingerprint.py",
              "run_protection/stage1_snapshot.py", "train.py", "training_step.py", "utils/__init__.py",
              "utils/checkpoint.py", "utils/color_and_resize.py", "utils/pretrained_weights.py",
              "utils/run_info.py", "utils/seed.py")


def code_component():
    return {f: sha256_file(os.path.join(REPO, f)) for f in CODE_FILES}


def _dist_version(name):
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def software_component():
    """Versions of the libraries that compute the results."""
    import cv2
    import numpy
    import PIL
    import torchvision
    v = {"python": platform.python_version(), "torch": torch.__version__,
         "torchvision": torchvision.__version__, "numpy": numpy.__version__, "pillow": PIL.__version__,
         "lpips": _dist_version("lpips"), "opencv": cv2.__version__,
         "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}
    # store plain str / int so checkpoints load with weights_only=True
    return {k: (None if x is None else int(x) if isinstance(x, int) and not isinstance(x, bool) else str(x))
            for k, x in v.items()}


def report_component():
    """Device and GPU name (for information only, never compared)."""
    gpu = _gpu_name()
    return {"device": "cuda" if gpu else "cpu", "gpu_name": gpu}


def build_identity(cfg, stage, arm, total_iters, limit_images, train_pairs, val_pairs, cache_files,
                   snapshot_path=None, with_validation=True, mode=None, recovery=False):
    rc = result_config(cfg)
    return {"version": IDENTITY_VERSION,
            "run": {"mode": mode, "stage": stage, "arm": arm, "recovery": bool(recovery),
                    "total_iters": total_iters, "limit_images": limit_images,
                    "with_validation": with_validation},
            "config_sha256": sha256_json(rc),
            "preprocessing_sha256": sha256_json({"scale": rc["scale"], "seed": rc["seed"], "data": rc["data"]}),
            "model": model_component(cfg, stage, with_validation),
            "data": data_component(cfg["paths"]["data_root"], train_pairs, val_pairs, cache_files),
            "code": code_component(),
            "software": software_component(),
            "snapshot_sha256": sha256_file(snapshot_path) if snapshot_path else None,
            "report": report_component()}


def identity_sha256(ident):
    """Hash of the identity, without the "report" section."""
    return sha256_json({k: v for k, v in ident.items() if k not in NOT_COMPARED})


def compare(stored, current, prefix=""):
    """List the keys where two identities differ (empty list = identical). Ignores "report"."""
    if isinstance(stored, dict) and isinstance(current, dict):
        out = []
        for k in sorted(set(stored) | set(current), key=str):
            if not prefix and k in NOT_COMPARED:
                continue
            p = f"{prefix}.{k}" if prefix else str(k)
            if k not in stored or k not in current:
                out.append(p)
            else:
                out += compare(stored[k], current[k], p)
        return out
    return [] if stored == current else [prefix]
