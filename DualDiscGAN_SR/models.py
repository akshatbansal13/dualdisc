"""Networks: the RRDBNet generator (ESRGAN-style) and the two discriminators D_s and D_f."""
import hashlib
import io
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from losses import spectral_map


class ResidualDenseBlock5C(nn.Module):
    def __init__(self, nf=64, gc=32, res_scale=0.2, slope=0.2):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(slope, inplace=True)
        self.res_scale = res_scale

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * self.res_scale + x


class RRDB(nn.Module):
    def __init__(self, nf=64, gc=32, res_scale=0.2, slope=0.2):
        super().__init__()
        self.RDB1 = ResidualDenseBlock5C(nf, gc, res_scale, slope)
        self.RDB2 = ResidualDenseBlock5C(nf, gc, res_scale, slope)
        self.RDB3 = ResidualDenseBlock5C(nf, gc, res_scale, slope)
        self.res_scale = res_scale

    def forward(self, x):
        return self.RDB3(self.RDB2(self.RDB1(x))) * self.res_scale + x


class RRDBNet(nn.Module):
    def __init__(self, in_nc=3, out_nc=3, nf=64, nb=23, gc=32, res_scale=0.2, lrelu_slope=0.2):
        super().__init__()
        self.conv_first = nn.Conv2d(in_nc, nf, 3, 1, 1)
        self.RRDB_trunk = nn.Sequential(*[RRDB(nf, gc, res_scale, lrelu_slope) for _ in range(nb)])
        self.trunk_conv = nn.Conv2d(nf, nf, 3, 1, 1)
        self.upconv1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.upconv2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.HRconv = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, out_nc, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(lrelu_slope, inplace=True)

    def forward(self, x):
        fea = self.conv_first(x)
        fea = fea + self.trunk_conv(self.RRDB_trunk(fea))
        fea = self.lrelu(self.upconv1(F.interpolate(fea, scale_factor=2, mode="nearest")))
        fea = self.lrelu(self.upconv2(F.interpolate(fea, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.HRconv(fea)))  # no output activation


def build_generator(cfg: dict) -> RRDBNet:
    g = cfg["generator"]
    return RRDBNet(g["in_nc"], g["out_nc"], g["nf"], g["nb"], g["gc"], g["res_scale"], g["lrelu_slope"])


class PatchDiscriminator(nn.Module):
    """D_s: PatchGAN on RGB. Four stride-2 convs, then one logit per patch (128x128 -> 8x8)."""

    def __init__(self, channels=(64, 128, 256, 512), kernel=4, stride=2, logit_kernel=3,
                 use_sn=True, slope=0.2, in_nc=3):
        super().__init__()
        sn = spectral_norm if use_sn else (lambda m: m)
        layers, c_in = [], in_nc
        for c in channels:
            layers += [sn(nn.Conv2d(c_in, c, kernel, stride, (kernel - stride) // 2 + (kernel - stride) % 2)),
                       nn.LeakyReLU(slope, inplace=True)]
            c_in = c
        layers.append(sn(nn.Conv2d(c_in, 1, logit_kernel, 1, logit_kernel // 2)))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class SpectralDiscriminator(nn.Module):
    """D_f: spectrum of the image -> stride-2 convs -> average pool -> linear -> one logit per image."""

    def __init__(self, mu: float, sigma: float, channels=(64, 128, 256, 256, 512), kernel=3,
                 stride=2, use_sn=True, slope=0.2):
        super().__init__()
        sn = spectral_norm if use_sn else (lambda m: m)
        self.mu, self.sigma = float(mu), float(sigma)
        layers, c_in = [], 1
        for c in channels:
            layers += [sn(nn.Conv2d(c_in, c, kernel, stride, kernel // 2)), nn.LeakyReLU(slope, inplace=True)]
            c_in = c
        self.cnn = nn.Sequential(*layers)
        self.fc = sn(nn.Linear(c_in, 1))

    def forward(self, rgb):
        s = spectral_map(rgb, self.mu, self.sigma)          # always float32
        h = self.cnn(s)
        return self.fc(h.mean(dim=(-2, -1))).squeeze(-1)


def build_disc_spatial(cfg: dict) -> PatchDiscriminator:
    d = cfg["disc_spatial"]
    return PatchDiscriminator(tuple(d["channels"]), d["kernel"], d["stride"], d["logit_kernel"],
                              d["spectral_norm"], d["lrelu_slope"])


def build_disc_spectral(cfg: dict, mu: float, sigma: float) -> SpectralDiscriminator:
    d = cfg["disc_spectral"]
    return SpectralDiscriminator(mu, sigma, tuple(d["channels"]), d["kernel"], d["stride"],
                                 d["spectral_norm"], d["lrelu_slope"])


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


#init checkpoint
def infer_rrdb_arch(sd: dict) -> dict:
    """Read the architecture sizes from a state dict."""
    blocks = {int(m.group(1)) for k in sd if (m := re.match(r"RRDB_trunk\.(\d+)\.", k))}
    return {"nb": len(blocks),
            "nf": sd["conv_first.weight"].shape[0],
            "gc": sd["RRDB_trunk.0.RDB1.conv1.weight"].shape[0],
            "in_nc": sd["conv_first.weight"].shape[1],
            "out_nc": sd["conv_last.weight"].shape[0],
            "has_two_upconvs": "upconv1.weight" in sd and "upconv2.weight" in sd and "upconv3.weight" not in sd}


def extract_state_dict(obj) -> dict:
    """Get the generator state dict from a raw dict, a common wrapper or a train.py checkpoint."""
    if isinstance(obj, dict) and isinstance(obj.get("trainer"), dict):
        obj = obj["trainer"]
    if isinstance(obj, dict):
        for key in ("params", "params_ema", "state_dict", "G"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
    return obj


class InitCheckpointError(RuntimeError):
    """Init checkpoint with the wrong hash, not plain weights, or the wrong architecture."""


def load_verified_init(model: RRDBNet, path: str, expected_sha256: str = None) -> dict:
    """Load pretrained RRDB weights after checking the file hash. Raises on any mismatch."""
    with open(path, "rb") as f:
        data = f.read()
    sha = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        raise InitCheckpointError(f"init checkpoint {path}: SHA-256 {sha} != expected {expected_sha256}; "
                                  "nothing was loaded")
    try:
        obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except Exception as e:
        raise InitCheckpointError(f"init checkpoint {path} cannot be loaded as plain weights "
                                  f"(weights_only=True): {type(e).__name__}") from e
    sd = extract_state_dict(obj)
    if not isinstance(sd, dict) or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in sd.items()):
        raise InitCheckpointError(f"init checkpoint {path} is not a plain state dict of tensors")
    own = model.state_dict()
    missing = sorted(set(own) - set(sd))
    unexpected = sorted(set(sd) - set(own))
    shape_mismatch = sorted(k for k in set(own) & set(sd) if own[k].shape != sd[k].shape)
    non_fp32 = sorted(k for k, v in sd.items() if v.dtype != torch.float32)
    arch = infer_rrdb_arch(sd)
    report = {"path": path, "sha256": sha, "num_tensors": len(sd), "num_params": int(sum(v.numel() for v in sd.values())),
              "missing_keys": missing, "unexpected_keys": unexpected, "shape_mismatches": shape_mismatch,
              "non_fp32_tensors": non_fp32, "inferred_arch": arch}
    problems = missing or unexpected or shape_mismatch or non_fp32 or not arch["has_two_upconvs"]
    if problems:
        raise InitCheckpointError(f"init checkpoint does not match RRDBNet: {report}")
    model.load_state_dict(sd, strict=True)
    return report
