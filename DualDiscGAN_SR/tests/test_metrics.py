import numpy as np
import pytest
import torch

from metrics import (LPIPSMetric, haar_hf, haar_hf_energy, haar_hf_error_from_y, haar_step, psnr_y,
                     radial_log_power, rse, ssim_y, tensor_to_uint8)
from utils.color_and_resize import imresize, rgb_to_y_studio


def natural_like(h=160, w=192, seed=0):
    """Random image with a 1/f-ish spectrum (smooth + detail), uint8 RGB."""
    rng = np.random.default_rng(seed)
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    amp = 1.0 / np.maximum(np.sqrt(fy ** 2 + fx ** 2), 1.0 / max(h, w))
    out = []
    for _ in range(3):
        ch = np.real(np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((h, w)))))
        out.append((ch - ch.min()) / (ch.max() - ch.min()))
    return (np.stack(out, -1) * 255).round().astype(np.uint8)


def blur(x):
    return imresize(imresize(x, 0.25), 4.0)


def noisy(x):
    return np.clip(x + np.random.default_rng(1).normal(0, 12, x.shape), 0, 255).round().astype(np.uint8)


def test_studio_y_endpoints():
    assert torch.allclose(rgb_to_y_studio(torch.ones(1, 3, 2, 2)), torch.tensor(235 / 255), atol=1e-6)
    assert torch.allclose(rgb_to_y_studio(torch.zeros(1, 3, 2, 2)), torch.tensor(16 / 255), atol=1e-6)


def test_psnr_ssim():
    x = natural_like()
    assert psnr_y(x, x) == float("inf") and ssim_y(x, x) == pytest.approx(1.0)
    a, b = np.full((40, 40, 3), 100, np.uint8), np.full((40, 40, 3), 110, np.uint8)
    d = 10 * (65.481 + 128.553 + 24.966) / 255.0  # studio-Y difference in 0..255 units
    assert psnr_y(a, b) == pytest.approx(10 * np.log10(255 ** 2 / d ** 2), rel=1e-9)
    y = x.copy()
    y[:4], y[:, -4:] = 0, 255
    assert psnr_y(x, y, border=4) == float("inf") and psnr_y(x, y, border=0) < 40
    with pytest.raises(TypeError):
        psnr_y(np.zeros((20, 20, 3)), np.zeros((20, 20, 3)))


def test_tensor_to_uint8_clamps_and_rounds():
    x = torch.tensor([[[-0.2, 0.5 / 255, 1.6 / 255, 1.3]]]).expand(3, 1, 4)
    out = tensor_to_uint8(x)
    assert out.dtype == np.uint8 and out[0, :, 0].tolist() == [0, 0, 2, 255]  # 0.5 rounds to even


def test_rse_identity_and_signs():
    hr = natural_like()
    r0 = rse(hr, hr, return_profiles=True)
    assert r0["rse"] == 0 and r0["rse_hf"] == 0 and r0["rse_bias_hf"] == 0
    assert r0["bin_edges"][16] == pytest.approx(0.125)        # HF band starts at the LR Nyquist
    rb = rse(blur(hr), hr)
    assert rb["rse_bias_hf"] < -1.0 and rb["rse_hf"] > 1.0
    assert rse(noisy(hr), hr)["rse_bias_hf"] > 0


def test_rse_period4_stripes_peak_at_quarter_frequency():
    hr = natural_like()
    stripes = 20 * np.cos(2 * np.pi * np.arange(hr.shape[1]) / 4)
    striped = np.clip(hr + stripes[None, :, None], 0, 255).round().astype(np.uint8)
    r = rse(striped, hr, return_profiles=True)
    assert r["rse_hf"] > 0.1 and r["rse_bias_hf"] > 0
    k, e = int(np.nanargmax(r["profile_sr"] - r["profile_hr"])), r["bin_edges"]
    assert abs((e[k] + e[k + 1]) / 2 - 0.25) <= 1 / 128


def test_rse_empty_bins_ignored():
    # at 120 px the first bin is empty; it must be NaN and skipped, not 0
    L = radial_log_power(np.random.default_rng(0).random((120, 120)))
    assert np.isnan(L[0]) and not np.isnan(L[1:]).any()
    a, b = natural_like(120, 120), natural_like(120, 120, seed=3)
    assert np.isfinite(rse(a, b)["rse"])


@pytest.mark.parametrize("a", [0.5, 2.0])
def test_scaled_float_image_gives_two_ln_a(a):
    y = np.random.default_rng(0).random((200, 240))
    assert np.nanmean(np.abs(radial_log_power(a * y) - radial_log_power(y))) == pytest.approx(
        2 * abs(np.log(a)), abs=1e-6)
    assert haar_hf_error_from_y(a * y, y)["haar_hf_err"] == pytest.approx(2 * abs(np.log(a)), abs=1e-7)


def test_haar_step_is_orthonormal_and_matches_matrix():
    def haar_matrix(n):
        m = np.zeros((n, n))
        for i in range(n // 2):
            m[i, 2 * i] = m[i, 2 * i + 1] = m[n // 2 + i, 2 * i] = 1 / np.sqrt(2)
            m[n // 2 + i, 2 * i + 1] = -1 / np.sqrt(2)
        return m
    x = np.random.default_rng(0).random((12, 16))
    ll, (h, v, d) = haar_step(x)
    assert sum(np.sum(t ** 2) for t in (ll, h, v, d)) == pytest.approx(np.sum(x ** 2), rel=1e-12)
    ref = haar_matrix(12) @ x @ haar_matrix(16).T
    for got, want in ((ll, ref[:6, :8]), (h, ref[6:, :8]), (v, ref[:6, 8:]), (d, ref[6:, 8:])):
        assert np.allclose(got, want)


def test_haar_frequency_placement():
    y, x = np.mgrid[0:64, 0:64]
    e1, e2 = haar_hf_energy(0.5 + 0.25 * (-1.0) ** (x + y))           # 0.5 cycles/pixel -> level 1
    assert e1 > 0 and e2 == pytest.approx(0, abs=1e-20)
    e1, e2 = haar_hf_energy(0.5 + 0.25 * np.where(x % 4 < 2, 1.0, -1.0))  # 0.25 cycles/pixel -> level 2
    assert e1 == pytest.approx(0, abs=1e-20) and e2 > 0


def test_haar_identity_blur_noise():
    hr = natural_like()
    r = haar_hf(hr, hr)
    assert r["haar_hf_err"] == 0 and r["haar_hf_bias"] == 0
    assert haar_hf(blur(hr), hr)["haar_hf_bias"] < 0
    assert haar_hf(noisy(hr), hr)["haar_hf_bias"] > 0


def test_lpips_identity_and_order():
    lp = LPIPSMetric("alex")
    hr = natural_like(96, 96)
    assert lp(hr, hr) == pytest.approx(0.0, abs=1e-6)
    assert lp(blur(hr), hr) > lp(imresize(imresize(hr, 0.5), 2.0), hr) > 0
