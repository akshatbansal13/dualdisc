"""One training step for the three arms: baseline, spectral_loss and dual.
Each step updates the discriminators first, then the generator."""
import math
from contextlib import nullcontext

import torch

from losses import (VGGLoss, d_hinge_loss, g_hinge_loss, l1_loss, load_spectral_stats,
                    spectral_l1_loss)
from models import build_disc_spatial, build_disc_spectral, build_generator
from torch.nn.utils import parametrize

ARMS = ("baseline", "spectral_loss", "dual")


@torch.no_grad()
def sn_power_iteration(d: torch.nn.Module) -> None:
    """Update d's spectral-norm estimates once, then switch d to eval mode so they stay fixed for
    the rest of this iteration (independent of the number of microbatches)."""
    d.train()
    for m in d.modules():
        if parametrize.is_parametrized(m, "weight"):
            _ = m.weight  # reading the weight in train mode runs one power iteration
    d.eval()


def _seeded(seed, fn):
    """Build a module with its own seed, so adding D_f does not change how D_s is initialised."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return fn()


class Trainer:
    def __init__(self, cfg: dict, arm: str, stage: int, device: str = None, vgg: VGGLoss = None):
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        if stage == 1 and arm != "baseline":
            raise ValueError("Stage 1 is shared: G + D_s only (arm=baseline)")
        self.cfg, self.arm, self.stage = cfg, arm, stage
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.amp = bool(cfg["optim"]["amp"]) and (self.device == "cuda" or bool(cfg["optim"].get("amp_cpu", False)))
        o, seed = cfg["optim"], cfg["seed"]

        self.G = _seeded(seed + 1, lambda: build_generator(cfg)).to(self.device)
        self.D_s = _seeded(seed + 2, lambda: build_disc_spatial(cfg)).to(self.device)
        self.vgg = (vgg or VGGLoss()).to(self.device)
        self.opt_g = torch.optim.Adam(self.G.parameters(), lr=o["lr_g"], betas=tuple(o["betas"]))
        self.opt_ds = torch.optim.Adam(self.D_s.parameters(), lr=o["lr_ds"], betas=tuple(o["betas"]))
        self.scaler_g = torch.amp.GradScaler(self.device, enabled=self.amp)
        self.scaler_ds = torch.amp.GradScaler(self.device, enabled=self.amp)

        self.D_f = self.opt_df = self.scaler_df = self.spec_stats = None
        if arm in ("dual", "spectral_loss"):
            self.spec_stats = load_spectral_stats(cfg["spectral_map"]["stats_file"])
        if arm == "dual":
            st = self.spec_stats
            self.D_f = _seeded(seed + 3, lambda: build_disc_spectral(cfg, st["mu"], st["sigma"])).to(self.device)
            self.opt_df = torch.optim.Adam(self.D_f.parameters(), lr=o["lr_df"], betas=tuple(o["betas"]))
            self.scaler_df = torch.amp.GradScaler(self.device, enabled=self.amp)

        self.base_lrs = {"g": o["lr_g"], "ds": o["lr_ds"], "df": o["lr_df"]}
        L = cfg["loss"]
        self.w_l1, self.w_vgg, self.lambda_s = L["w_l1"], L["w_vgg"], L["lambda_s"]
        self.lambda_spec = {"dual": L["lambda_f"], "spectral_loss": L["lambda_fft"]}.get(arm, 0.0)
        self.ramp_iters = L["spectral_ramp_iters"]

    # helpers
    def autocast(self):
        return torch.autocast(device_type=self.device, dtype=torch.float16) if self.amp else nullcontext()

    def discriminators(self):
        return [d for d in (self.D_s, self.D_f) if d is not None]

    def spectral_weight(self, stage2_iter: int) -> float:
        if self.arm == "baseline":
            return 0.0
        ramp = 1.0 if self.ramp_iters <= 0 else min(1.0, stage2_iter / self.ramp_iters)
        return ramp * self.lambda_spec

    def set_lr(self, stage_iter: int, total_iters: int):
        """Stage 1: constant learning rate. Stage 2: multiply by gamma at each milestone (all optimizers)."""
        factor = 1.0
        if self.stage == 2:
            t = self.cfg["train"]
            for frac in t["lr_milestones_frac"]:
                if stage_iter >= int(round(frac * total_iters)):
                    factor *= t["lr_gamma"]
        for opt, key in ((self.opt_g, "g"), (self.opt_ds, "ds"), (self.opt_df, "df")):
            if opt is not None:
                for grp in opt.param_groups:
                    grp["lr"] = self.base_lrs[key] * factor
        return factor

    #the step
    def train_step(self, lr_batch, hr_batch, stage2_iter: int = 0, microbatch: int = None) -> dict:
        mb = microbatch or self.cfg["data"]["microbatch"]
        B = lr_batch.shape[0]
        if B % mb:
            raise ValueError("effective batch must be divisible by the microbatch")
        n_acc = B // mb
        lr_batch = lr_batch.to(self.device, non_blocking=True)
        hr_batch = hr_batch.to(self.device, non_blocking=True)
        chunks = list(zip(lr_batch.split(mb), hr_batch.split(mb)))
        log = {}
        acc = lambda k, v: log.__setitem__(k, log.get(k, 0.0) + float(v) / n_acc)  # noqa: E731

        
        self.G.train()
        for d in self.discriminators():
            sn_power_iteration(d)  # one spectral-norm update per iteration
            for p in d.parameters():
                p.requires_grad_(True)
        self.opt_ds.zero_grad(set_to_none=True)
        if self.D_f is not None:
            self.opt_df.zero_grad(set_to_none=True)
        for lr, hr in chunks:
            with torch.no_grad(), self.autocast():
                sr = self.G(lr)
            sr = sr.detach().float()
            with self.autocast():
                real_s, fake_s = self.D_s(hr), self.D_s(sr)
                loss_ds = d_hinge_loss(real_s, fake_s)
            self.scaler_ds.scale(loss_ds / n_acc).backward()
            acc("d_s/loss", loss_ds.detach())
            acc("d_s/real_logit", real_s.detach().float().mean())
            acc("d_s/fake_logit", fake_s.detach().float().mean())
            if self.D_f is not None:
                with self.autocast():
                    real_f, fake_f = self.D_f(hr), self.D_f(sr)
                    loss_df = d_hinge_loss(real_f, fake_f)
                self.scaler_df.scale(loss_df / n_acc).backward()
                acc("d_f/loss", loss_df.detach())
                acc("d_f/real_logit", real_f.detach().float().mean())
                acc("d_f/fake_logit", fake_f.detach().float().mean())
        self.scaler_ds.step(self.opt_ds)
        self.scaler_ds.update()
        if self.D_f is not None:
            self.scaler_df.step(self.opt_df)
            self.scaler_df.update()

       
        for d in self.discriminators():
            for p in d.parameters():
                p.requires_grad_(False)
        w_spec = self.spectral_weight(stage2_iter)
        self.opt_g.zero_grad(set_to_none=True)
        for lr, hr in chunks:
            with self.autocast():
                sr = self.G(lr)
                l1 = l1_loss(sr, hr)
                vgg = self.vgg(sr, hr)
                adv_s = g_hinge_loss(self.D_s(sr))
                total = self.w_l1 * l1 + self.w_vgg * vgg + self.lambda_s * adv_s
                if self.arm == "dual":
                    adv_f = g_hinge_loss(self.D_f(sr))
                    total = total + w_spec * adv_f
            if self.arm == "spectral_loss":
                lspec = spectral_l1_loss(sr, hr, self.spec_stats["mu"], self.spec_stats["sigma"])  # fp32
                total = total + w_spec * lspec
            self.scaler_g.scale(total / n_acc).backward()
            acc("g/l1_raw", l1.detach()); acc("g/l1_w", self.w_l1 * l1.detach())          # noqa: E702
            acc("g/vgg_raw", vgg.detach()); acc("g/vgg_w", self.w_vgg * vgg.detach())    # noqa: E702
            acc("g/adv_s_raw", adv_s.detach()); acc("g/adv_s_w", self.lambda_s * adv_s.detach())  # noqa: E702
            if self.arm == "dual":
                acc("g/adv_f_raw", adv_f.detach()); acc("g/adv_f_w", w_spec * adv_f.detach())  # noqa: E702
            if self.arm == "spectral_loss":
                acc("g/spec_raw", lspec.detach()); acc("g/spec_w", w_spec * lspec.detach())  # noqa: E702
            acc("g/total", total.detach())
        self.scaler_g.unscale_(self.opt_g)
        gnorm = torch.nn.utils.clip_grad_norm_(self.G.parameters(), self.cfg["optim"]["grad_clip_g"])
        self.scaler_g.step(self.opt_g)
        self.scaler_g.update()
        for d in self.discriminators():
            for p in d.parameters():
                p.requires_grad_(True)

        gnorm = float(gnorm)
        # an inf/NaN grad norm means AMP overflow: the scaler skipped this step
        log["g/step_skipped"] = float(not math.isfinite(gnorm))
        log["g/grad_norm_preclip"] = gnorm if math.isfinite(gnorm) else float("nan")
        log["spectral_weight"] = w_spec
        log["scale/g"] = float(self.scaler_g.get_scale()) if self.amp else 1.0
        log["scale/ds"] = float(self.scaler_ds.get_scale()) if self.amp else 1.0
        if self.scaler_df is not None:
            log["scale/df"] = float(self.scaler_df.get_scale()) if self.amp else 1.0
        # any non-finite loss or logit stops training
        log["nonfinite"] = [k for k, v in log.items()
                            if k != "g/grad_norm_preclip" and not math.isfinite(v)]
        return log

    #  state
    def state_dict(self) -> dict:
        s = {"arm": self.arm, "stage": self.stage, "config": self.cfg,
             "G": self.G.state_dict(), "D_s": self.D_s.state_dict(),
             "opt_g": self.opt_g.state_dict(), "opt_ds": self.opt_ds.state_dict(),
             "scaler_g": self.scaler_g.state_dict(), "scaler_ds": self.scaler_ds.state_dict()}
        if self.D_f is not None:
            s.update({"D_f": self.D_f.state_dict(), "opt_df": self.opt_df.state_dict(),
                      "scaler_df": self.scaler_df.state_dict()})
        if self.spec_stats is not None:
            s["spectral_stats_hash"] = self.spec_stats["hash"]
        return s

    def load_state_dict(self, s: dict, strict_arm: bool = True):
        """Load a full checkpoint (strict_arm=True), or start Stage 2 from the Stage-1 snapshot
        (strict_arm=False: loads G and D_s only; D_f starts fresh)."""
        if strict_arm and (s["arm"] != self.arm or s["stage"] != self.stage):
            raise ValueError(f"checkpoint is arm={s['arm']} stage={s['stage']}, "
                             f"trainer is arm={self.arm} stage={self.stage}")
        self.G.load_state_dict(s["G"])
        self.D_s.load_state_dict(s["D_s"])
        self.opt_g.load_state_dict(s["opt_g"])
        self.opt_ds.load_state_dict(s["opt_ds"])
        self.scaler_g.load_state_dict(s["scaler_g"])
        self.scaler_ds.load_state_dict(s["scaler_ds"])
        if strict_arm and self.D_f is not None:
            self.D_f.load_state_dict(s["D_f"])
            self.opt_df.load_state_dict(s["opt_df"])
            self.scaler_df.load_state_dict(s["scaler_df"])
        if self.spec_stats is not None and "spectral_stats_hash" in s \
                and s["spectral_stats_hash"] != self.spec_stats["hash"]:
            raise RuntimeError("spectral stats changed since this checkpoint was written")
