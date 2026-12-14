"""Run bookkeeping: config loading, environment info, git state, hashes and JSON / CSV files."""
import csv
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# config, environment and JSON files 

def load_config(path: str, overrides=None) -> dict:
    """Load the YAML config and apply overrides like 'loss.lambda_f=0.005'."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        *parents, last = key.split(".")
        for p in parents:
            node = node[p]
        if last not in node:
            raise KeyError(f"unknown config key: {key}")
        node[last] = yaml.safe_load(val)
    return cfg


def env_info() -> dict:
    import torch
    info = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "argv": sys.argv,
    }
    for mod in ("torchvision", "numpy", "PIL", "cv2", "skimage", "scipy", "lpips", "yaml"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except ImportError:
            info[mod] = None
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        info["git_commit"] = None
    return info


def write_run_info(run_dir: str, cfg: dict, extra: dict = None) -> None:
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    rec = {"env": env_info(), **(extra or {})}
    with open(os.path.join(run_dir, "run_info.jsonl"), "a") as f:  # one line per start or resume
        f.write(json.dumps(rec) + "\n")


def read_jsonl(path):
    """Read a JSON-lines file. A broken last line (from a crash) is skipped; any other broken line
    is an error."""
    if not os.path.exists(path):
        return []
    lines = [ln for ln in open(path).read().split("\n") if ln.strip()]
    out = []
    for i, ln in enumerate(lines):
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                print(f"dropping a half-written last line of {path}")
                break
            raise RuntimeError(f"{path}: damaged line {i + 1}")
    return out


def write_jsonl(path, entries):
    """Rewrite a JSON-lines file safely (temp file, then rename)."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in entries)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json_atomic(path, obj, indent=2):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# git state, hashes, evaluation output 

def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def config_sha256(cfg):
    """SHA-256 of the config values (key order does not matter)."""
    return hashlib.sha256(yaml.safe_dump(cfg, sort_keys=True).encode()).hexdigest()


def git_state():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
                                         cwd=REPO).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                             text=True, stderr=subprocess.DEVNULL, cwd=REPO).strip())
        return {"commit": commit, "tracked_files_modified": dirty}
    except Exception:
        return {"commit": None, "tracked_files_modified": None}


def command_line():
    return " ".join(shlex.quote(x) for x in [sys.executable, *sys.argv])


def write_results(out_dir, rows, rec):
    """Write per_image.csv and run.json to out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    write_csv_atomic(os.path.join(out_dir, "per_image.csv"), rows)
    write_json_atomic(os.path.join(out_dir, "run.json"), rec, indent=1)


def write_csv_atomic(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
