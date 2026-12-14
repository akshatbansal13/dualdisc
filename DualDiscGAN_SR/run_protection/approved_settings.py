"""Check that a training run uses exactly the approved settings.
Modes: pilot (200 images, 2k + 4k iters), smoke (10 + 10 iters), main (all images)."""
INIT_SHA256 = "f372b59f22929e1bc83fa58d78215c96f976de3b2eaeee736da1b348913da6cc"

APPROVED = {   # config key -> approved value
    "seed": 0, "scale": 4,
    "data.hr_crop": 128, "data.lr_crop": 32, "data.augment": True, "data.effective_batch": 16,
    "data.microbatch": 16, "data.use_npy_cache": True, "data.pilot_num_images": 200,
    "generator.in_nc": 3, "generator.out_nc": 3, "generator.nf": 64, "generator.nb": 23, "generator.gc": 32,
    "generator.res_scale": 0.2, "generator.lrelu_slope": 0.2, "generator.init_sha256": INIT_SHA256,
    "generator.init_input_order": "RGB",
    "disc_spatial.channels": [64, 128, 256, 512], "disc_spatial.kernel": 4, "disc_spatial.stride": 2,
    "disc_spatial.logit_kernel": 3, "disc_spatial.spectral_norm": True, "disc_spatial.lrelu_slope": 0.2,
    "disc_spectral.channels": [64, 128, 256, 256, 512], "disc_spectral.kernel": 3, "disc_spectral.stride": 2,
    "disc_spectral.spectral_norm": True, "disc_spectral.lrelu_slope": 0.2,
    "spectral_map.eps_mag": 1.0e-12, "spectral_map.sigma_floor": 1.0e-6, "spectral_map.stats_num_crops": 2000,
    "spectral_map.stats_seed": 12345,
    "loss.w_l1": 0.01, "loss.w_vgg": 1.0, "loss.vgg_layer": "conv5_4", "loss.lambda_s": 0.005,
    "loss.spectral_ramp_iters": 2000, "loss.gan_type": "hinge",
    "optim.betas": [0.9, 0.999], "optim.lr_g": 1.0e-4, "optim.lr_ds": 1.0e-4, "optim.lr_df": 5.0e-5,
    "optim.grad_clip_g": 10.0, "optim.amp": True, "optim.amp_cpu": False, "optim.ema": False,
    "train.lr_milestones_frac": [0.5, 0.75], "train.lr_gamma": 0.5, "train.ckpt_every": 1000,
    "train.val_every": 2000, "train.val_limit": None, "train.log_every": 100,
    "eval.shave": 4, "eval.lpips_net": "alex", "eval.fp32": True,
    "rse.num_bins": 64, "rse.r_max": 0.5, "rse.hf_start_bin": 16, "rse.log_eps": 1.0e-10,
    "pilot.num_images": 200, "pilot.stage1_iters": 2000, "pilot.stage2_iters": 4000,
    "pilot.lambda_f_grid": [0.002, 0.005, 0.02], "pilot.lambda_fft_grid": [0.01, 0.1, 1.0],
    "pilot.widen.lambda_f.below": [0.001, 0.0005], "pilot.widen.lambda_f.above": [0.05, 0.1],
    "pilot.widen.lambda_fft.below": [0.001, 0.0001], "pilot.widen.lambda_fft.above": [10.0, 100.0],
    "pilot.max_extra_runs_per_arm": 2, "pilot.lpips_margin": 0.005,
    "pilot.collapse.window_iters": 1000, "pilot.collapse.max_df_loss": 0.05, "pilot.collapse.min_logit_gap": 4.0,
    "pilot.recovery_lr_df": 2.5e-5,
    "pilot.smoke.stage1_iters": 10, "pilot.smoke.stage2_iters": 10, "pilot.smoke.arm": "dual",
    "pilot.smoke.val_limit": 5,
    "budget.final_t4_gpu_hours": 20,
}
# Smoke runs log, save and validate more often. These never change the model, loss or data.
SMOKE = {"train.val_every": 10, "train.ckpt_every": 5, "train.log_every": 5, "train.val_limit": 5}
# Keys that may take any value: paths, loader workers, the two lambdas (checked per arm below)
# and the main-run lengths.
FREE = ("data.num_workers", "generator.init_checkpoint", "generator.external_esrgan", "spectral_map.stats_file",
        "loss.lambda_f", "loss.lambda_fft", "train.stage1_iters", "train.stage2_iters")

MODES = ("smoke", "pilot", "main")
ARMS = ("baseline", "spectral_loss", "dual")
ARM_LAMBDA_KEY = {"dual": "lambda_f", "spectral_loss": "lambda_fft"}
_MISSING = object()


class PilotConfigError(ValueError):
    pass


def _flat(node, prefix=""):
    if isinstance(node, dict):
        return {k2: v for k, v1 in node.items() for k2, v in _flat(v1, f"{prefix}{k}.").items()}
    return {prefix[:-1]: node}


def same(a, b) -> bool:
    """Equality that does not treat True as 1 or None as anything else."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if a is None or b is None:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def allowed_lambdas(arm, mode="pilot"):
    """Allowed lambdas for this arm: the grid, plus the widening values outside smoke mode."""
    key = ARM_LAMBDA_KEY[arm]
    grid = APPROVED[f"pilot.{key}_grid"]
    if mode == "smoke":
        return list(grid)
    return grid + APPROVED[f"pilot.widen.{key}.below"] + APPROVED[f"pilot.widen.{key}.above"]


def validate_run_request(cfg, mode, stage, arm, total_iters, limit_images, stage1_iters=None, recovery=False):
    if mode not in MODES:
        raise PilotConfigError(f"mode {mode!r} is not one of {MODES}")
    if stage not in (1, 2) or isinstance(stage, bool):
        raise PilotConfigError(f"stage {stage!r} is not 1 or 2")
    if arm not in ARMS:
        raise PilotConfigError(f"arm {arm!r} is not one of {ARMS}")
    flat = _flat(cfg) if isinstance(cfg, dict) else {}
    p = []
    if stage == 1 and arm != "baseline":
        p.append(f"arm {arm!r}: Stage 1 is the shared G + D_s run (baseline)")
    if mode == "smoke" and stage == 2 and arm != APPROVED["pilot.smoke.arm"]:
        p.append(f"arm {arm!r}: a smoke Stage 2 uses arm {APPROVED['pilot.smoke.arm']!r} only")

    # run length and number of training images
    if mode == "main":
        src = "train"
        want_total, want_s1 = flat.get(f"train.stage{stage}_iters"), flat.get("train.stage1_iters")
        for k in ("train.stage1_iters", "train.stage2_iters"):
            if not (isinstance(flat.get(k), int) and not isinstance(flat.get(k), bool) and flat[k] > 0):
                p.append(f"{k}: {flat.get(k)!r} is not a positive number of iterations")
        if limit_images is not None:
            p.append(f"training images {limit_images!r}: a main run uses all DIV2K train images "
                     "(do not pass --limit-images)")
    else:
        src, want_n = ("pilot.smoke" if mode == "smoke" else "pilot"), APPROVED["pilot.num_images"]
        want_total, want_s1 = APPROVED[f"{src}.stage{stage}_iters"], APPROVED[f"{src}.stage1_iters"]
        if limit_images != want_n:
            p.append(f"training images {limit_images!r} != pilot.num_images = {want_n} (pass --limit-images {want_n})")
    if total_iters != want_total:
        p.append(f"iterations {total_iters!r} != {src}.stage{stage}_iters = {want_total} (pass --iters {want_total})")
    if stage == 2 and stage1_iters != want_s1:
        p.append(f"Stage-1 snapshot iterations {stage1_iters!r} != {src}.stage1_iters = {want_s1} "
                 f"(pass --stage1-iters {want_s1})")
    if stage == 1 and stage1_iters is not None:
        p.append("--stage1-iters is a Stage-2 option")

    rec = recovery is True and mode == "pilot" and stage == 2 and arm == "dual"
    if not isinstance(recovery, bool):
        p.append(f"recovery {recovery!r} is not True / False")
    elif recovery and not rec:
        p.append("a recovery rerun exists only for a pilot Stage-2 dual run")

    # every approved value must match (with the smoke / recovery exceptions)
    want = dict(APPROVED, **(SMOKE if mode == "smoke" else {}))
    if rec:
        want["optim.lr_df"] = APPROVED["pilot.recovery_lr_df"]
    for key, w in want.items():
        got = flat.get(key, _MISSING)
        what = ("smoke value" if mode == "smoke" and key in SMOKE else
                "recovery value" if rec and key == "optim.lr_df" else "approved")
        if got is _MISSING:
            p.append(f"{key}: missing ({what} {w!r})")
        elif not same(got, w):
            p.append(f"{key}: {got!r} != {what} {w!r}")
    p += [f"{k}: not an approved key" for k in flat
          if k not in APPROVED and k not in FREE and not k.startswith("paths.")]

    for a, key in ARM_LAMBDA_KEY.items():
        got = flat.get(f"loss.{key}", _MISSING)
        if got is _MISSING:
            p.append(f"loss.{key}: missing")
        elif a == arm and not any(same(got, x) for x in allowed_lambdas(a, mode)):
            why = "not an approved grid value" if mode == "smoke" else "not an approved grid or widening value"
            p.append(f"loss.{key}: {got!r} is not allowed for this run: {why}")
        elif a != arm and not any(same(got, x) for x in APPROVED[f"pilot.{key}_grid"]):
            p.append(f"loss.{key}: {got!r} (unused by this arm) must keep a grid value")
    if p:
        raise PilotConfigError(f"{mode} Stage-{stage} {arm} run refused before anything was created:\n  "
                               + "\n  ".join(p))
