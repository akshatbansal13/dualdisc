"""Set up BSD100 / Urban100 and write data/manifest.csv (called by scripts/download.sh data).
Usage: python scripts/prepare_data.py --root data [--manifest-only]"""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import mod_crop, read_rgb  # noqa: E402
from utils.color_and_resize import imresize  # noqa: E402

SETS = ("BSD100", "Urban100")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def write_hashes(rows_paths, root, out):
    with ThreadPoolExecutor(8) as ex:
        hashes = list(ex.map(sha256, rows_paths))
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "size", "sha256"])
        for p, h in zip(rows_paths, hashes):
            w.writerow([os.path.relpath(p, root).replace(os.sep, "/"), os.path.getsize(p), h])
    print(f"wrote {out} ({len(rows_paths)} files)")



def write_manifest(root):
    """Step 2: write hash lists for the images and for the downloaded archives."""
    files = []
    for sub in ("DIV2K", "benchmark"):
        for dp, _, fs in os.walk(os.path.join(root, sub)):
            files += [os.path.join(dp, f) for f in fs if not f.startswith(".")]
    write_hashes(sorted(files), root, os.path.join(root, "manifest.csv"))
    raw = os.path.join(root, "_raw")
    if not os.path.isdir(raw):
        return
    archives = sorted(os.path.join(raw, f) for f in os.listdir(raw) if f.endswith((".zip", ".tar.gz")))
    write_hashes(archives, root, os.path.join(root, "manifest_archives.csv"))




def validate_resizer(root, n=10):
    """Check that our bicubic resize matches the official DIV2K LR images."""
    hrs = sorted(glob.glob(os.path.join(root, "DIV2K/DIV2K_valid_HR/*.png")))[:n]
    out = []
    for h in hrs:
        stem = os.path.splitext(os.path.basename(h))[0]
        L = read_rgb(os.path.join(root, f"DIV2K/DIV2K_valid_LR_bicubic/X4/{stem}x4.png")).astype(int)
        M = imresize(mod_crop(read_rgb(h), 4), 0.25).astype(int)
        d = np.abs(M - L)
        out.append({"image": stem, "mean_abs": float(d.mean()), "max_abs": int(d.max()),
                    "frac_exact": float((d == 0).mean())})
    worst = max(r["mean_abs"] for r in out)
    if worst > 0.25:
        raise SystemExit(f"imresize does not reproduce DIV2K MATLAB bicubic (worst mean abs {worst})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./data")
    ap.add_argument("--manifest-only", action="store_true", help="skip the test-set step (DIV2K-only staging)")
    a = ap.parse_args()
    if not a.manifest_only:
        prepare_test_sets(a.root)
    write_manifest(a.root)


def prepare_test_sets(root):
    """Step 1: crop HR to a multiple of 4 and make bicubic x4 LR for BSD100 / Urban100."""
    report = {"lr_generator": "utils/color_and_resize.py (NumPy MATLAB-style bicubic, antialias on, a=-0.5)",
              "numpy_version": np.__version__,
              "pillow_version": Image.__version__,
              "hr_rule": "HR cropped bottom/right to multiple of 4, saved as PNG",
              "resizer_validation_vs_DIV2K_valid_official_LR": validate_resizer(root),
              "sets": {}}
    for ds in SETS:
        hr_src = sorted(glob.glob(os.path.join(root, "_raw", ds, "HR", "*", "*.png")))
        if len(hr_src) != 100:
            raise SystemExit(f"{ds}: expected 100 HR images, found {len(hr_src)}")
        hr_dir = os.path.join(root, "benchmark", ds, "HR")
        lr_dir = os.path.join(root, "benchmark", ds, "LR_bicubic", "X4")
        os.makedirs(hr_dir, exist_ok=True)
        os.makedirs(lr_dir, exist_ok=True)
        cropped, cmp = 0, []
        for h in hr_src:
            name = os.path.basename(h)
            H = read_rgb(h)
            Hm = mod_crop(H, 4)
            cropped += Hm.shape != H.shape
            L = imresize(Hm, 0.25)
            assert L.shape[:2] == (Hm.shape[0] // 4, Hm.shape[1] // 4)
            Image.fromarray(Hm).save(os.path.join(hr_dir, name))
            Image.fromarray(L).save(os.path.join(lr_dir, name))
            prov = glob.glob(os.path.join(root, "_raw", ds, "LR_x4", "*", name))
            if prov:
                P = read_rgb(prov[0]).astype(int)
                if P.shape == L.shape:
                    d = np.abs(P - L.astype(int))
                    cmp.append((float(d.mean()), int(d.max())))
        report["sets"][ds] = {
            "num_images": len(hr_src), "hr_mod4_cropped": cropped,
            "downloaded_LR_vs_generated": {
                "mean_of_mean_abs": float(np.mean([c[0] for c in cmp])) if cmp else None,
                "max_abs": int(max(c[1] for c in cmp)) if cmp else None, "n": len(cmp)},
            "source": f"huggingface.co/datasets/eugenesiow/{ds} (data/{ds}_HR.tar.gz)"}
        print(ds, report["sets"][ds])
    with open(os.path.join(root, "benchmark", "staging_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("resizer validation:", [(r["image"], round(r["mean_abs"], 3), r["max_abs"])
                                  for r in report["resizer_validation_vs_DIV2K_valid_official_LR"]])


if __name__ == "__main__":
    main()
