"""Train the model. See README.md and KAGGLE.md for full commands.
Example: python train.py --mode pilot --stage 1 --iters 2000 --limit-images 200 --run-dir runs/pilot/s1
Every run is checked against the approved settings first; add --resume to continue a run."""
import argparse
import json
import math
import os
import time
from datetime import datetime, timezone

import numpy as np
import torch

from data import align_hr_to_lr, build_train_dataset, eval_dataset, make_train_loader, read_rgb
from run_protection.approved_settings import PilotConfigError, validate_run_request
from run_protection.run_fingerprint import IdentityError, build_identity, compare, identity_sha256
from run_protection.stage1_snapshot import SnapshotError, check_finished, load_verified_snapshot
from utils.checkpoint import (CheckpointLoadError, atomic_save, load_checkpoint, resolve_resume,
                              save_training_state, sha256_file)
from utils.run_info import load_config, read_jsonl, write_json_atomic, write_jsonl, write_run_info
from utils.run_info import git_state
from utils.seed import seed_everything

RUN_MODES = ("smoke", "pilot", "main", "test")   # "test" is for tests only
WINDOW_SUM_KEYS = ("d_f/loss", "d_f/real_logit", "d_f/fake_logit")   # raw sums, used by summarize_pilot


#validation
class _ModuleUpscaler:
    """Upscale an LR uint8 image with the current generator (fp32, no autocast)."""

    def __init__(self, G, device):
        self.G, self.device = G, device

    @torch.no_grad()
    def __call__(self, lr_u8):
        from metrics import tensor_to_uint8
        x = torch.from_numpy(lr_u8.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(self.device)
        return tensor_to_uint8(self.G(x))


def validate(trainer, cfg, lpips_fn, limit):
    from evaluate import evaluate
    trainer.G.eval()
    try:
        _, summary = evaluate(_ModuleUpscaler(trainer.G, trainer.device), eval_dataset(cfg, "div2k_valid"),
                              None, limit, lpips_fn, log=lambda *_: None)
    finally:
        trainer.G.train()
    return {k: v["mean"] for k, v in summary.items() if isinstance(v, dict)} | {"num_images": summary["num_images"]}


#run protection
def expected_val_images(cfg):
    n = len(eval_dataset(cfg, "div2k_valid"))
    lim = cfg["train"].get("val_limit")
    return min(n, lim) if lim else n


class CacheMismatchError(IdentityError):
    """An npy cache file does not match its PNG image."""


def verify_cache(ds, cache_files):
    """Check that every npy cache file holds exactly the image decoded from its PNG.
    Training reads the cache, so a stale or edited cache file is refused."""
    bad = []
    for name, hp, lp in ds.pairs:
        lr = read_rgb(lp)
        want = {"lr": lr, "hr": align_hr_to_lr(read_rgb(hp), lr, ds.scale)}
        for path in cache_files[name]:
            kind = os.path.basename(path)[len(name) + 1:-len(".npy")]
            got, why = _load_cache_array(path)
            ok = got is not None and got.dtype == want[kind].dtype and got.shape == want[kind].shape \
                and np.array_equal(got, want[kind])
            if not ok:
                bad.append(f"data.train_cache.{name}.{name}_{kind}.npy ({path}{': ' + why if why else ''})")
    _refuse_cache(bad)


def _load_cache_array(path):
    """Return (array, None), or (None, reason) if the file is not a readable plain npy array."""
    try:
        return np.load(path, mmap_mode="r", allow_pickle=False), None
    except (ValueError, OSError, EOFError) as e:
        return None, f"unreadable, {type(e).__name__}"


def _refuse_cache(bad):
    if bad:
        raise CacheMismatchError(
            f"{len(bad)} npy cache file(s) do not hold the decoded training image: " + ", ".join(bad[:20])
            + ". No run folder, checkpoint, model or record was created. Delete these cache files (they are "
            "rebuilt from the verified PNGs) and start again.")


def training_inputs(cfg, limit_images):
    """Return the training dataset, its cache files and the validation pairs."""
    ds = build_train_dataset(cfg, limit_images)
    cache_files = None
    if ds.store.cache_dir:
        # existing cache files must be readable; their content is checked later in verify_cache
        _refuse_cache([f"data.train_cache.{n}.{n}_{k}.npy ({p}: {why})"
                       for n, _, _ in ds.pairs for k in ("hr", "lr")
                       for p in [os.path.join(ds.store.cache_dir, f"{n}_{k}.npy")]
                       if os.path.exists(p) for why in [_load_cache_array(p)[1]] if why])
        ds.store.ensure_all()  # build missing cache files now so they can be hashed
        cache_files = {n: [os.path.join(ds.store.cache_dir, f"{n}_{k}.npy") for k in ("hr", "lr")]
                       for n, _, _ in ds.pairs}
    val_pairs = eval_dataset(cfg, "div2k_valid").pairs if cfg["train"]["val_every"] else []
    return ds, cache_files, val_pairs


def trim_logs_to_checkpoint(run_dir, start):
    """On resume, drop log entries written after the checkpoint. Returns how many were dropped.
    A validation at the checkpoint iteration is dropped too, because it is run again."""
    dropped = 0
    for name, keep in (("train_log.jsonl", lambda e: e["stage_iter"] <= start),
                       ("val_log.jsonl", lambda e: e["stage_iter"] < start)):
        path = os.path.join(run_dir, name)
        if os.path.exists(path):
            entries = read_jsonl(path)
            kept = [e for e in entries if keep(e)]
            dropped += len(entries) - len(kept)
            write_jsonl(path, kept)
    return dropped


def verify_finished(run_dir, identity_sha):
    """Check a finished run: final.pt matches the hash in final.json and the run identity is unchanged.
    Returns a list of problems (empty means OK)."""
    try:
        with open(os.path.join(run_dir, "final.json")) as f:
            fj = json.load(f)
    except (OSError, ValueError) as e:
        return [f"final.json is unreadable ({e})"]
    if not isinstance(fj, dict):
        return ["final.json is not a JSON object"]
    problems = []
    final_pt = os.path.join(run_dir, "final.pt")
    final_sha = sha256_file(final_pt) if os.path.exists(final_pt) else None
    if final_sha != fj.get("sha256"):
        problems.append(f"final.pt SHA-256 {final_sha} != final.json {fj.get('sha256')}")
    if identity_sha != fj.get("run_identity_sha256"):
        problems.append(f"current run identity {identity_sha[:12]}... != final.json "
                        f"{str(fj.get('run_identity_sha256'))[:12]}...")
    return problems


def check_run_request(args, cfg):
    """Check a run request before anything is created. Returns (mode, recovery)."""
    mode = getattr(args, "mode", None)
    recovery = getattr(args, "recovery", False)
    if mode not in RUN_MODES:
        raise SystemExit(f"a training run needs --mode smoke, pilot or main (got {mode!r}); nothing was created")
    if mode != "test":
        try:
            validate_run_request(cfg, mode=mode, stage=args.stage, arm=args.arm, total_iters=args.iters,
                                 limit_images=args.limit_images, stage1_iters=getattr(args, "stage1_iters", None),
                                 recovery=recovery)
        except PilotConfigError as e:
            raise SystemExit(str(e))
    elif recovery is not False:
        raise SystemExit("a recovery rerun is a pilot-mode run; nothing was created")
    return mode, recovery


def train(args, cfg):
    mode, recovery = check_run_request(args, cfg)
    try:
        return _train(args, cfg, mode, recovery)
    except (SnapshotError, CheckpointLoadError, CacheMismatchError) as e:
        raise SystemExit(str(e))


def _train(args, cfg, mode, recovery):
    from models import InitCheckpointError, load_verified_init
    from training_step import Trainer

    arm = "baseline" if args.stage == 1 else args.arm
    t_cfg = cfg["train"]
    total = args.iters or (t_cfg["stage1_iters"] if args.stage == 1 else t_cfg["stage2_iters"])
    run_dir = args.run_dir
    stage1_iters = getattr(args, "stage1_iters", None) or t_cfg["stage1_iters"]
    run_id = os.path.basename(os.path.normpath(os.path.abspath(run_dir)))
    if args.stage == 2 and not args.snapshot:
        raise SystemExit("Stage 2 needs --snapshot (the Stage-1 final.pt)")
    if args.stage == 2:
        check_finished(args.snapshot)  

   
    final_json = os.path.join(run_dir, "final.json")
    finished = bool(args.resume) and os.path.exists(final_json)
    ck = None
    if not finished:
        ck = resolve_resume(run_dir, args.resume)
        if not ck:
            if args.resume:
                raise SystemExit(f"--resume: no checkpoint in {run_dir}. The folder is kept as it is; "
                                 "start the run again in a NEW --run-dir.")
            if os.path.isdir(run_dir) and os.listdir(run_dir):
                raise SystemExit(f"{run_dir} already holds files: use --resume, or choose a new --run-dir")

    ds, cache_files, val_pairs = training_inputs(cfg, args.limit_images)
    identity = build_identity(cfg, args.stage, arm, total, args.limit_images, ds.pairs, val_pairs, cache_files,
                              snapshot_path=args.snapshot if args.stage == 2 else None,
                              with_validation=bool(t_cfg["val_every"]), mode=mode, recovery=recovery)
    identity_sha = identity_sha256(identity)
    if cache_files is not None:
        verify_cache(ds, cache_files)
    if finished:
        problems = verify_finished(run_dir, identity_sha)
        if problems:
            raise SystemExit(f"finished run {run_dir} failed verification; nothing was changed:\n  "
                             + "\n  ".join(problems))
        print(f"{run_dir} is already finished (final.pt hash and run identity verified); nothing to do")
        return
    snap = snap_info = None
    if args.stage == 2 and not ck:   
        snap, snap_info = load_verified_snapshot(args.snapshot, cfg, identity, stage1_iters)

    os.makedirs(run_dir, exist_ok=True)
    trainer = Trainer(cfg, arm, args.stage)
    dev = trainer.device
    extra = {"mode": mode, "recovery": recovery, "stage": args.stage, "arm": arm, "total_iters": total,
             "limit_images": args.limit_images, "run_id": run_id, "run_identity_sha256": identity_sha,
             "software": identity["software"], "report": identity["report"]}

    lpips_fn = None
    if t_cfg["val_every"]:
        from metrics import LPIPSMetric
        lpips_fn = LPIPSMetric(cfg["eval"]["lpips_net"], dev)

    pending_val = False
    log_path, val_path = os.path.join(run_dir, "train_log.jsonl"), os.path.join(run_dir, "val_log.jsonl")
    if ck:
        state = load_checkpoint(ck, map_location=dev)
        diffs = compare(state.get("run_identity") or {}, identity)
        if diffs:
            raise SystemExit(f"refusing to resume {ck}: the run identity differs in {len(diffs)} place(s): "
                             + ", ".join(diffs[:20]))
        if args.stage == 2:   # the starting snapshot must still pass its checks
            load_verified_snapshot(args.snapshot, cfg, identity, stage1_iters)
        trainer.load_state_dict(state["trainer"], strict_arm=True)
        start, offset = state["stage_iter"], state["global_offset"]
        extra.update(resumed_from=ck, resumed_sha256=sha256_file(ck))
        # training is deterministic, so logs after the checkpoint are simply written again;
        # a validation due at this iteration is run again too
        dropped = trim_logs_to_checkpoint(run_dir, start)
        pending_val = bool(t_cfg["val_every"]) and start > 0 and (start % t_cfg["val_every"] == 0 or start == total)
        print(f"resumed {ck} at stage iteration {start}" + (" (its validation is run again)" if pending_val else "")
              + (f"; {dropped} log entries after the checkpoint dropped" if dropped else ""))
    elif args.stage == 1:
        init = cfg["generator"]["init_checkpoint"]
        sha = identity["model"]["init_checkpoint_sha256"]
        if cfg["generator"].get("init_sha256") and sha != cfg["generator"]["init_sha256"]:
            raise RuntimeError(f"init checkpoint hash {sha} != pinned {cfg['generator']['init_sha256']}")
        # load the init weights only if they still match the hash in the run identity
        try:
            load_verified_init(trainer.G, init, expected_sha256=sha)
        except InitCheckpointError as e:
            raise SystemExit(f"{e} (the file changed after the run identity was computed, or is not a "
                             "plain RRDB checkpoint)")
        trainer.G.to(dev)
        start, offset = 0, 0
        extra.update(init_checkpoint=init, init_sha256=sha)
    else:
        trainer.load_state_dict(snap["trainer"], strict_arm=False)
        start, offset = 0, snap["stage_iter"]  # data continues where Stage 1 stopped
        extra.update(snap_info)
        del snap
    write_run_info(run_dir, cfg, extra)
    n_val_expected = expected_val_images(cfg) if t_cfg["val_every"] else 0

    def run_validation(stage_iter, **flags):
        v = validate(trainer, cfg, lpips_fn, t_cfg.get("val_limit"))
        v.update(stage_iter=stage_iter, global_iter=offset + stage_iter, expected_images=n_val_expected,
                 complete=v["num_images"] == n_val_expected, **flags)
        with open(val_path, "a") as f:
            f.write(json.dumps(v) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if not v["complete"]:
            raise RuntimeError(f"validation at {stage_iter} used {v['num_images']} of {n_val_expected} images")
        return v

    loader = make_train_loader(cfg, offset + start, total - start, dataset=ds)
    on_cuda = torch.device(dev).type == "cuda"
    if on_cuda:
        torch.cuda.reset_peak_memory_stats()
    if pending_val:
        run_validation(start, redone_after_resume=True)

    agg, n_agg, t0 = {}, 0, time.time()
    for i, batch in enumerate(loader, start=start):
        lr_factor = trainer.set_lr(i, total)
        log = trainer.train_step(batch["lr"], batch["hr"], stage2_iter=i if args.stage == 2 else 0)
        if log.pop("nonfinite"):
            atomic_save({"stage_iter": i, "trainer": trainer.state_dict(), "log": log},
                        os.path.join(run_dir, "nonfinite_dump.pt"))
            raise FloatingPointError(f"non-finite loss at stage iteration {i}: {log}")
        for k, v in log.items():
            if math.isfinite(v):
                agg[k] = agg.get(k, 0.0) + v
        agg["g/step_skipped_count"] = agg.get("g/step_skipped_count", 0.0) + log["g/step_skipped"]
        n_agg += 1
        done = i + 1
        if done % t_cfg["log_every"] == 0 or done == total:
            dt = time.time() - t0
            rec = {k: v / n_agg for k, v in agg.items() if k != "g/step_skipped_count"}
            rec.update(stage_iter=done, n_iters=n_agg, sums={k: agg[k] for k in WINDOW_SUM_KEYS if k in agg},
                       global_iter=offset + done, lr_factor=lr_factor,
                       it_per_s=n_agg / dt, skipped_g_steps=agg.get("g/step_skipped_count", 0.0))
            if on_cuda:
                rec["peak_vram_GB"] = torch.cuda.max_memory_allocated() / 1e9
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{arm} s{args.stage}] it {done}/{total} " + " ".join(
                f"{k}={rec[k]:.4g}" for k in ("g/total", "g/vgg_raw", "g/adv_s_raw", "d_s/loss", "d_f/loss",
                                             "g/spec_raw", "it_per_s") if k in rec))
            agg, n_agg, t0 = {}, 0, time.time()
        if done % t_cfg["ckpt_every"] == 0 or done == total:
            save_training_state(run_dir, done, {"stage_iter": done, "global_offset": offset,
                                                "run_identity": identity, "trainer": trainer.state_dict()})
        if t_cfg["val_every"] and (done % t_cfg["val_every"] == 0 or done == total):
            v = run_validation(done)
            print(f"[val] it {done}: " + " ".join(f"{k}={v[k]:.4f}" for k in ("psnr_y", "lpips", "rse_hf")))

    # a final.pt without final.json (interrupted finish) is simply overwritten
    final_state = {"stage_iter": total, "global_offset": offset, "run_identity": identity,
                   "trainer": trainer.state_dict()}
    final = os.path.join(run_dir, "final.pt")
    atomic_save(final_state, final)
    final_sha = sha256_file(final)
    vals = read_jsonl(val_path)
    rec = {"final": final, "sha256": final_sha, "mode": mode, "stage": args.stage, "arm": arm,
           "recovery": recovery, "stage_iters": total, "global_iters_end": offset + total, "run_id": run_id,
           "run_identity_sha256": identity_sha, "lambda_f": cfg["loss"]["lambda_f"],
           "lambda_fft": cfg["loss"]["lambda_fft"], "lr_df": cfg["optim"]["lr_df"],
           "final_val": vals[-1] if vals else None, "git": git_state(),
           "completed_utc": datetime.now(timezone.utc).isoformat()}
    write_json_atomic(final_json, rec)   # writing final.json marks the run as finished
    print("final checkpoint:", rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--mode", choices=["smoke", "pilot", "main"], help="smoke, pilot or main (required)")
    ap.add_argument("--recovery", action="store_true",
                    help="D_f-collapse recovery rerun (P7, chosen by hand): pilot Stage-2 dual only, "
                         "with --set optim.lr_df=2.5e-5")
    ap.add_argument("--stage", type=int, choices=[1, 2])
    ap.add_argument("--arm", choices=["baseline", "spectral_loss", "dual"], default="baseline")
    ap.add_argument("--snapshot", help="Stage-1 final.pt (Stage 2 only)")
    ap.add_argument("--iters", type=int, help="stage length (pilot.*, pilot.smoke.* or train.stage{1,2}_iters)")
    ap.add_argument("--resume", nargs="?", const="auto", default=None,
                    help="resume from latest checkpoint in --run-dir, or from the given path")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--limit-images", type=int, default=None, help="first N DIV2K train images (pilot / smoke)")
    ap.add_argument("--stage1-iters", type=int, default=None,
                    help="Stage 2: iterations the Stage-1 snapshot must hold (default train.stage1_iters)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    if args.stage is None:
        raise SystemExit("--stage is required for training")
    if args.stage == 1 and args.arm != "baseline":
        raise SystemExit("Stage 1 is shared (G + D_s): do not pass --arm")
    if args.mode is None:
        raise SystemExit("--mode smoke, --mode pilot or --mode main is required for training")
    train(args, cfg)


if __name__ == "__main__":
    main()
