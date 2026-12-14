"""Tests for the generator, losses and the training step."""
import copy
import math
import os

import pytest
import torch

import losses
import models
import training_step as trainer_mod
from losses import d_hinge_loss, g_hinge_loss, load_spectral_stats, log_magnitude, spectral_l1_loss, VGGLoss
from models import RRDBNet, SpectralDiscriminator, build_generator, count_params, load_verified_init
from training_step import Trainer
from utils.run_info import load_config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATS = os.path.join(REPO, "configs/spectral_stats.json")


@pytest.fixture(scope="module")
def vgg():
    return VGGLoss()


@pytest.fixture
def cfg():
    c = load_config(os.path.join(REPO, "configs/default.yaml"))
    c["spectral_map"]["stats_file"] = STATS
    c["generator"].update(nf=8, nb=1, gc=4)  # tiny G for CPU tests (D_s / D_f full size)
    c["optim"]["amp"] = False
    return c


def batch(n=4, lr=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 3, lr, lr, generator=g), torch.rand(n, 3, 4 * lr, 4 * lr, generator=g)


def _grads(t):
    return [p.grad.clone() for p in t.G.parameters()]


def test_generator_size_shape_and_linear_output():
    assert count_params(build_generator(load_config(os.path.join(REPO, "configs/default.yaml")))) == 16_697_987
    g = RRDBNet(nf=16, nb=2, gc=8)
    with torch.no_grad():
        assert g(torch.rand(2, 3, 32, 20)).shape == (2, 3, 128, 80)
        g.conv_last.bias.fill_(5.0)
        assert g(torch.rand(1, 3, 8, 8)).min() > 1.0   # output is not squashed into [0,1]


def test_strict_loader_rejects_mismatch(tmp_path):
    torch.save(RRDBNet(nf=16, nb=2, gc=8).state_dict(), tmp_path / "ok.pth")
    assert load_verified_init(RRDBNet(nf=16, nb=2, gc=8), str(tmp_path / "ok.pth"))["missing_keys"] == []
    torch.save(RRDBNet(nf=16, nb=3, gc=8).state_dict(), tmp_path / "bad.pth")  # one extra RRDB block
    with pytest.raises(RuntimeError):
        load_verified_init(RRDBNet(nf=16, nb=2, gc=8), str(tmp_path / "bad.pth"))


def test_hinge_values():
    assert d_hinge_loss(torch.full((3, 1, 8, 8), 2.0), torch.full((3, 1, 8, 8), -2.0)).item() == 0.0
    assert d_hinge_loss(torch.zeros(5), torch.zeros(5)).item() == 2.0
    x = torch.tensor([0.5, -1.5, 3.0])
    assert g_hinge_loss(x).item() == pytest.approx(-x.mean().item())


def test_sinusoid_peak_at_expected_bin():
    H = W = 128
    u, v = 10, 5
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    s = log_magnitude((0.5 + 0.25 * torch.cos(2 * math.pi * (u * xx / W + v * yy / H))).expand(1, 3, H, W).clone())[0, 0]
    c = (H // 2, W // 2)
    s[c[0] - 2:c[0] + 3, c[1] - 2:c[1] + 3] = -1  # mask DC and its Hann leakage
    assert divmod(int(s.argmax()), W) in {(c[0] + v, c[1] + u), (c[0] - v, c[1] - u)}


def test_stats_hash_verified(tmp_path):
    import json
    st = json.load(open(STATS))
    st["mu"] += 1e-3
    (tmp_path / "bad.json").write_text(json.dumps(st))
    with pytest.raises(RuntimeError):
        load_spectral_stats(str(tmp_path / "bad.json"))


def test_spectral_gradients_reach_sr_and_are_finite_on_zero_image():
    st = load_spectral_stats(STATS)
    torch.manual_seed(0)
    D_f, hr = SpectralDiscriminator(st["mu"], st["sigma"]), torch.rand(2, 3, 64, 64)
    for loss_fn in (lambda x: g_hinge_loss(D_f(x)), lambda x: spectral_l1_loss(x, hr, st["mu"], st["sigma"])):
        sr = torch.rand(2, 3, 64, 64, requires_grad=True)
        loss_fn(sr).backward()
        assert torch.isfinite(sr.grad).all() and sr.grad.abs().sum() > 0
        sr = torch.zeros(2, 3, 64, 64, requires_grad=True)  # at |F| = 0 the gradient stays finite
        loss_fn(sr).backward()
        assert torch.isfinite(sr.grad).all()


def test_baseline_never_touches_spectral_parts(cfg, vgg, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("baseline must not call the spectral transform")
    monkeypatch.setattr(models, "spectral_map", boom)
    monkeypatch.setattr(losses, "log_magnitude", boom)
    monkeypatch.setattr(trainer_mod, "spectral_l1_loss", boom)
    monkeypatch.setattr(trainer_mod, "load_spectral_stats", boom)
    t = Trainer(cfg, "baseline", stage=2, device="cpu", vgg=vgg)
    assert t.D_f is None and t.opt_df is None
    log = t.train_step(*batch(), stage2_iter=5000, microbatch=2)
    assert not any(k.startswith(("d_f/", "g/adv_f", "g/spec")) for k in log)


def test_lambda_zero_arms_match_baseline_gradients(cfg, vgg):
    lr, hr = batch()
    c0 = copy.deepcopy(cfg)
    c0["loss"]["lambda_f"] = c0["loss"]["lambda_fft"] = 0.0
    tb = Trainer(cfg, "baseline", 2, "cpu", vgg)
    arms = [Trainer(c0, arm, 2, "cpu", vgg) for arm in ("dual", "spectral_loss")]  # built before any step
    lb = tb.train_step(lr, hr, stage2_iter=5000, microbatch=2)
    for t in arms:
        assert t.train_step(lr, hr, stage2_iter=5000, microbatch=2)["g/total"] == lb["g/total"]
        assert all(torch.equal(a, b) for a, b in zip(_grads(tb), _grads(t)))
        assert all(torch.equal(a, b) for a, b in zip(tb.G.parameters(), t.G.parameters()))


def test_ramp_and_lr_schedule(cfg, vgg):
    t = Trainer(cfg, "dual", 2, "cpu", vgg)
    lam = cfg["loss"]["lambda_f"]
    assert t.spectral_weight(0) == 0.0 and t.spectral_weight(1000) == pytest.approx(0.5 * lam)
    assert t.spectral_weight(2000) == pytest.approx(lam)
    for it, f in ((49, 1.0), (50, 0.5), (75, 0.25)):
        assert t.set_lr(it, 100) == f
        assert t.opt_g.param_groups[0]["lr"] == pytest.approx(1e-4 * f)
        assert t.opt_df.param_groups[0]["lr"] == pytest.approx(5e-5 * f)
    assert Trainer(cfg, "baseline", 1, "cpu", vgg).set_lr(10_000, 100) == 1.0  # Stage 1 constant
    with pytest.raises(ValueError):
        Trainer(cfg, "dual", 1, "cpu", vgg)


def test_microbatch_accumulation_matches_full_batch(cfg, vgg):
    lr, hr = batch(4)
    a, b = Trainer(cfg, "dual", 2, "cpu", vgg), Trainer(cfg, "dual", 2, "cpu", vgg)
    a.train_step(lr, hr, 5000, microbatch=4)
    b.train_step(lr, hr, 5000, microbatch=1)
    # equal up to float rounding (a real bug would give a much larger difference)
    for x, y in zip(_grads(a), _grads(b)):
        assert (x - y).abs().max() <= 1e-2 * x.abs().max() + 1e-9
    for d1, d2 in ((a.D_s, b.D_s), (a.D_f, b.D_f)):
        for (n, x), (_, y) in zip(d1.named_buffers(), d2.named_buffers()):  # one spectral-norm update per step
            assert torch.equal(x, y), n


def test_stage2_from_stage1_snapshot(cfg, vgg):
    s1 = Trainer(cfg, "baseline", 1, "cpu", vgg)
    s1.train_step(*batch(), 0, microbatch=4)
    snap = copy.deepcopy(s1.state_dict())
    t = Trainer(cfg, "dual", 2, "cpu", vgg)
    t.load_state_dict(snap, strict_arm=False)
    assert all(torch.equal(a, b) for a, b in zip(s1.G.parameters(), t.G.parameters()))
    with pytest.raises(ValueError):
        Trainer(cfg, "dual", 2, "cpu", vgg).load_state_dict(snap, strict_arm=True)


@pytest.mark.slow
@pytest.mark.parametrize("arm", ["baseline", "dual"])
def test_200_fp16_steps_no_nan(cfg, vgg, arm):
    c = copy.deepcopy(cfg)
    c["optim"]["amp"], c["optim"]["amp_cpu"] = True, True
    c["loss"]["spectral_ramp_iters"] = 20
    t = Trainer(c, arm, 2, "cpu", vgg)
    skipped = 0
    for i in range(200):
        log = t.train_step(*batch(4, 8, seed=i), stage2_iter=i, microbatch=2)
        assert log["nonfinite"] == [], (i, log)
        skipped += log["g/step_skipped"]
    assert skipped <= 20 and all(torch.isfinite(p).all() for p in t.G.parameters())
