"""Evaluate a method on a dataset (PSNR, SSIM, LPIPS, RSE, Haar HF).
Writes <out>/per_image.csv and <out>/run.json. Test sets need --test-set-ok."""
import argparse
import hashlib
import json
import os
import subprocess
import time

import numpy as np
import torch

from data import eval_dataset
from metrics import LPIPSMetric, haar_hf, psnr_y, rse, ssim_y, tensor_to_uint8
from models import build_generator, extract_state_dict
from utils.checkpoint import load_checkpoint
from utils.color_and_resize import imresize
from utils.run_info import REPO, env_info, load_config
from utils.run_info import command_line, config_sha256, git_state, sha256_file, write_results

TEST_SETS = ("bsd100", "urban100")


def analysis_plan_commit():
    try:
        out = subprocess.check_output(["git", "log", "-n", "1", "--format=%H", "--", "docs/analysis_plan.md"],
                                      text=True, stderr=subprocess.DEVNULL, cwd=REPO).strip()
        return out or None
    except Exception:
        return None


class Upscaler:
    """Turns an LR uint8 image into an SR uint8 image."""

    def __init__(self, method, cfg, ckpt=None, input_order="RGB", device="cpu"):
        self.method, self.order, self.device = method, input_order, device
        if method == "rrdb":
            self.g = build_generator(cfg)
            self.g.load_state_dict(extract_state_dict(load_checkpoint(ckpt)), strict=True)
            self.g.eval().to(device).float()

    @torch.no_grad()
    def __call__(self, lr_u8: np.ndarray) -> np.ndarray:
        if self.method == "bicubic":
            return imresize(lr_u8, 4.0)
        x = torch.from_numpy(lr_u8.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        if self.order == "BGR":
            x = x[:, [2, 1, 0]]
        y = self.g(x.to(self.device))
        if self.order == "BGR":
            y = y[:, [2, 1, 0]]
        return tensor_to_uint8(y)


def save_profiles(out_dir, name, m):
    """Save one image's RSE radial profiles to <out_dir>/radial_profiles/<name>.npz."""
    d = os.path.join(out_dir, "radial_profiles")
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, f"{name}.npz"), profile_sr=m["profile_sr"], profile_hr=m["profile_hr"],
             bin_edges=m["bin_edges"])


def evaluate(up, ds, out_dir=None, limit=None, lpips_fn=None, save_images=False, log=print,
             save_radial_profiles=False):
    """Score the first `limit` images (all if None). Returns (rows, summary): per-image results and
    the mean / std of each metric."""
    rows = []
    n = min(len(ds), limit or len(ds))
    t0 = time.time()
    for i in range(n):
        s = ds[i]
        lr, hr = tensor_to_uint8(s["lr"]), tensor_to_uint8(s["hr"])
        sr = up(lr)
        r = {"name": s["name"], "psnr_y": psnr_y(sr, hr), "ssim_y": ssim_y(sr, hr)}
        if lpips_fn is not None:
            r["lpips"] = lpips_fn(sr, hr)
        m = rse(sr, hr, return_profiles=save_radial_profiles)
        r.update({k: m[k] for k in ("rse", "rse_hf", "rse_bias_hf")})
        r.update(haar_hf(sr, hr))
        r["sr_sha256"] = hashlib.sha256(np.ascontiguousarray(sr).tobytes()).hexdigest()
        rows.append(r)
        if out_dir and save_radial_profiles:
            save_profiles(out_dir, s["name"], m)
        if out_dir and save_images:
            from PIL import Image
            os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
            Image.fromarray(sr).save(os.path.join(out_dir, "images", f"{s['name']}.png"))
        log(f"[{i + 1}/{n}] {s['name']} " + " ".join(f"{k}={v:.4f}" for k, v in r.items() if isinstance(v, float))
            + f"  ({time.time() - t0:.0f}s)")
    keys = [k for k in rows[0] if isinstance(rows[0][k], float)]
    summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows]))}
               for k in keys}
    summary["num_images"] = n
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--method", choices=["bicubic", "rrdb"], required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--input-order", choices=["RGB", "BGR"], default="RGB")
    ap.add_argument("--dataset", default="div2k_valid", choices=["div2k_valid", *TEST_SETS])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--save-images", action="store_true")
    ap.add_argument("--save-profiles", action="store_true",
                    help="also save each image's RSE radial profiles to <out>/radial_profiles/")
    ap.add_argument("--test-set-ok", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="replace earlier results in --out")
    a = ap.parse_args()

    if a.dataset in TEST_SETS:
        commit = analysis_plan_commit()
        if not (a.test_set_ok and commit):
            raise SystemExit("Refusing to evaluate a TEST set: commit docs/analysis_plan.md first and pass "
                             "--test-set-ok (plan section 5).")
    cfg = load_config(a.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False  # use true fp32
    torch.backends.cudnn.allow_tf32 = False
    if os.path.exists(os.path.join(a.out, "per_image.csv")) and not a.overwrite:
        raise SystemExit(f"{a.out} already holds results: pass --overwrite to replace them")
    ckpt_sha = sha256_file(a.ckpt) if a.ckpt else None
    exp = cfg["generator"].get("init_sha256")
    if a.ckpt and os.path.abspath(a.ckpt) == os.path.abspath(cfg["generator"]["init_checkpoint"]) and ckpt_sha != exp:
        raise SystemExit(f"init checkpoint SHA-256 {ckpt_sha} != pinned {exp}")
    ds = eval_dataset(cfg, a.dataset)
    up = Upscaler(a.method, cfg, a.ckpt, a.input_order, device)
    lp = None if a.no_lpips else LPIPSMetric(cfg["eval"]["lpips_net"], device)
    rows, summary = evaluate(up, ds, a.out, a.limit, lp, a.save_images, log=lambda s: print(s, flush=True),
                             save_radial_profiles=a.save_profiles)
    rec = {"command": command_line(), "method": a.method, "ckpt": a.ckpt, "ckpt_sha256": ckpt_sha,
           "input_order": a.input_order, "dataset": a.dataset, "num_images": summary["num_images"],
           "lpips": not a.no_lpips, "device": device, "config": cfg, "config_path": a.config,
           "config_sha256": config_sha256(cfg), "git_state": git_state(), "env": env_info(),
           "summary": summary}
    write_results(a.out, rows, rec)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
