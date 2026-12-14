"""Check the Stage-1 final.pt before a Stage-2 run starts from it.
Refused unless its hash, contents, config and run identity all match."""
import hashlib
import io
import json
import os

import torch

from run_protection.run_fingerprint import compare, identity_sha256, result_config, sha256_json

FINAL_NAME = "final.pt"
# config keys Stage 2 may change (none of them is used in Stage 1)
STAGE2_MAY_DIFFER = ("loss.lambda_f", "loss.lambda_fft", "optim.lr_df")
# identity parts that always differ between Stage 1 and Stage 2
IDENTITY_MAY_DIFFER = ("run.stage", "run.arm", "run.recovery", "run.total_iters", "config_sha256",
                       "model.init_checkpoint_sha256", "snapshot_sha256")
STAGE1_TRAINER_KEYS = {"arm", "stage", "config", "G", "D_s", "opt_g", "opt_ds", "scaler_g", "scaler_ds"}
SNAPSHOT_KEYS = {"stage_iter", "global_offset", "run_identity", "trainer"}


class SnapshotError(RuntimeError):
    pass


def _same(a, b):
    """Equal and of the same type (so True != 1)."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _read_json_object(path, what):
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError) as e:
        raise SnapshotError(f"Stage-1 snapshot rejected: {what} {path} is unreadable ({e})")
    if not isinstance(d, dict):
        raise SnapshotError(f"Stage-1 snapshot rejected: {what} {path} is not a JSON object")
    return d


def _flat(x, prefix=""):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(_flat(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    return {prefix: x}


def config_differences(stage1_cfg, stage2_cfg):
    """Config keys that differ between the two stages, ignoring STAGE2_MAY_DIFFER."""
    a, b = _flat(result_config(stage1_cfg)), _flat(result_config(stage2_cfg))
    return sorted(k for k in set(a) | set(b)
                  if k not in STAGE2_MAY_DIFFER and (k not in a or k not in b or not _same(a[k], b[k])))


def check_finished(path):
    """Quick check that the path is a final.pt next to a final.json. Returns both paths."""
    path = os.path.abspath(path)
    if os.path.basename(path) != FINAL_NAME:
        raise SnapshotError(f"Stage-1 snapshot {path} rejected: it must be the {FINAL_NAME} of a finished "
                            "Stage-1 run, not an intermediate checkpoint")
    run_dir = os.path.dirname(os.path.realpath(path))
    fj_path = os.path.join(run_dir, "final.json")
    if not os.path.isfile(path) or not os.path.isfile(fj_path):
        raise SnapshotError(f"Stage-1 snapshot {path} rejected: the Stage-1 run is not finished "
                            f"({'final.json' if os.path.isfile(path) else FINAL_NAME} missing in {run_dir})")
    return path, fj_path


def load_verified_snapshot(path, cfg, stage2_identity, stage1_iters):
    """Check and load the snapshot. Returns (checkpoint, info), or raises SnapshotError."""
    path, fj_path = check_finished(path)
    with open(path, "rb") as f:
        data = f.read()
    sha = hashlib.sha256(data).hexdigest()
    fj = _read_json_object(fj_path, "final.json")
    s2_run = stage2_identity.get("run") if isinstance(stage2_identity.get("run"), dict) else {}
    mode = s2_run.get("mode")
    problems = []

    def want(ok, msg):
        if not ok:
            problems.append(msg)

    def fail(when):
        if problems:
            raise SnapshotError(f"Stage-1 snapshot {path} rejected{when}; nothing was changed:\n  "
                                + "\n  ".join(problems))

    # heck the file hash and final.json before loading anything
    want(fj.get("sha256") == sha, f"SHA-256 {sha[:12]}... != final.json {str(fj.get('sha256'))[:12]}...")
    want(stage2_identity.get("snapshot_sha256") == sha, "the file changed after the Stage-2 run identity was computed")
    want(mode is not None, "the Stage-2 run identity names no mode")
    want(_same(fj.get("stage"), 1) and fj.get("arm") == "baseline" and _same(fj.get("stage_iters"), stage1_iters),
         f"final.json says stage {fj.get('stage')!r} arm {fj.get('arm')!r} with {fj.get('stage_iters')!r} "
         f"iterations, expected Stage 1 baseline with {stage1_iters}")
    want(fj.get("mode") == mode, f"final.json mode {fj.get('mode')!r} != this Stage-2 run's mode {mode!r}")
    fail(" before its contents were loaded")

    #  load and check the contents
    try:
        snap = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except Exception as e:   # damaged file or not a plain checkpoint
        raise SnapshotError(f"Stage-1 snapshot {path} rejected: cannot be loaded as a plain checkpoint ({e})")
    if not isinstance(snap, dict) or not isinstance(snap.get("trainer"), dict):
        raise SnapshotError(f"Stage-1 snapshot {path} rejected: not a training checkpoint")
    tr = snap["trainer"]
    ident = snap.get("run_identity") if isinstance(snap.get("run_identity"), dict) else {}
    run = ident.get("run") if isinstance(ident.get("run"), dict) else {}
    ident_sha = identity_sha256(ident) if ident else None
    want(set(snap) == SNAPSHOT_KEYS, f"snapshot keys {sorted(set(snap) ^ SNAPSHOT_KEYS)} differ from a final.pt")
    want(set(tr) == STAGE1_TRAINER_KEYS,
         f"trainer state keys {sorted(set(tr) ^ STAGE1_TRAINER_KEYS)} differ from a Stage-1 state")
    want(_same(tr.get("stage"), 1) and tr.get("arm") == "baseline",
         f"trainer state is stage {tr.get('stage')!r} arm {tr.get('arm')!r}, not Stage 1 baseline")
    want(isinstance(tr.get("config"), dict), "no config in the trainer state")
    want(_same(snap.get("stage_iter"), stage1_iters),
         f"checkpoint holds {snap.get('stage_iter')!r} Stage-1 iterations, expected {stage1_iters}")
    want(_same(snap.get("global_offset"), 0), f"global offset {snap.get('global_offset')!r} != 0")
    want(bool(ident), "no run identity stored in the snapshot")
    want(_same(run.get("stage"), 1) and run.get("arm") == "baseline" and _same(run.get("total_iters"), stage1_iters),
         f"stored identity run {run} is not Stage 1 baseline with {stage1_iters} iterations")
    want(run.get("mode") == mode and run.get("recovery") is False,
         f"stored identity run mode {run.get('mode')!r} / recovery {run.get('recovery')!r}: a {mode!r} Stage 2 "
         f"needs a non-recovery Stage 1 of mode {mode!r}")
    want(fj.get("run_identity_sha256") == ident_sha,
         f"identity stored in the snapshot ({str(ident_sha)[:12]}...) != final.json "
         f"({str(fj.get('run_identity_sha256'))[:12]}...)")
    if isinstance(tr.get("config"), dict):
        want(ident.get("config_sha256") == sha256_json(result_config(tr["config"])),
             "config in the trainer state does not match the config hash in the stored identity")
        diff = config_differences(tr["config"], cfg)
        want(not diff, "Stage-2 config differs from the Stage-1 config in: " + ", ".join(diff[:20]))
    want((ident.get("model") or {}).get("init_checkpoint_sha256") == cfg["generator"]["init_sha256"],
         "Stage 1 did not start from the pinned init checkpoint")
    if ident:
        diff = [d for d in compare(ident, stage2_identity) if d not in IDENTITY_MAY_DIFFER]
        want(not diff, "Stage-2 run identity differs from the Stage-1 identity in: " + ", ".join(diff[:20]))
    fail("")
    return snap, {"snapshot": path, "snapshot_sha256": sha, "stage1_run_id": fj.get("run_id"),
                  "stage1_run_dir": os.path.dirname(fj_path), "stage1_iters": stage1_iters}
