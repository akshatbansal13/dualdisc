"""Colour conversions (torch) and a MATLAB-style bicubic resize (NumPy)."""
import numpy as np
import torch


# colour conversions 

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _rgb(x: torch.Tensor):
    if x.shape[-3] != 3:
        raise ValueError(f"expected 3 channels at dim -3, got shape {tuple(x.shape)}")
    return x[..., 0:1, :, :], x[..., 1:2, :, :], x[..., 2:3, :, :]


def to_vgg(x: torch.Tensor) -> torch.Tensor:
    """Normalise [0,1] RGB for VGG-19 (ImageNet mean / std)."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=x.dtype, device=x.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=x.dtype, device=x.device).view(3, 1, 1)
    return (x - mean) / std


def to_lpips(x: torch.Tensor) -> torch.Tensor:
    """[0,1] -> [-1,1], the range LPIPS expects."""
    return x * 2.0 - 1.0


def rgb_to_y_studio(x: torch.Tensor) -> torch.Tensor:
    """Studio-range luma (as MATLAB rgb2ycbcr). Used for PSNR / SSIM."""
    r, g, b = _rgb(x)
    return (16.0 + 65.481 * r + 128.553 * g + 24.966 * b) / 255.0


def rgb_to_y_full(x: torch.Tensor) -> torch.Tensor:
    """Full-range luma in [0,1]. Used for the FFT-based losses and metrics."""
    r, g, b = _rgb(x)
    return 0.299 * r + 0.587 * g + 0.114 * b


# bicubic resize 

def _cubic(x):
    ax = np.abs(x)
    ax2, ax3 = ax ** 2, ax ** 3
    return ((1.5 * ax3 - 2.5 * ax2 + 1) * (ax <= 1)
            + (-0.5 * ax3 + 2.5 * ax2 - 4 * ax + 2) * ((ax > 1) & (ax <= 2)))


def _contributions(in_len, out_len, scale, antialias=True):
    kernel_width = 4.0
    if scale < 1 and antialias:
        kernel = lambda x: scale * _cubic(scale * x)  
        kernel_width /= scale
    else:
        kernel = _cubic
    x = np.arange(1, out_len + 1, dtype=np.float64)
    u = x / scale + 0.5 * (1 - 1 / scale)           # output pixel centre in input pixels (1-based)
    left = np.floor(u - kernel_width / 2)
    p = int(np.ceil(kernel_width)) + 2
    idx = left[:, None] + np.arange(p)[None, :]     # input pixels that contribute (1-based)
    w = kernel(u[:, None] - idx)
    w = w / w.sum(axis=1, keepdims=True)
    
    aux = np.concatenate([np.arange(in_len), np.arange(in_len - 1, -1, -1)])
    idx = aux[np.mod(idx - 1, aux.size).astype(np.int64)]
    keep = np.any(w != 0, axis=0)
    return w[:, keep], idx[:, keep]


def _resize_axis(img, axis, out_len, scale, antialias):
    w, idx = _contributions(img.shape[axis], out_len, scale, antialias)
    img = np.moveaxis(img, axis, 0)
    out = np.einsum("op,op...->o...", w, img[idx])
    return np.moveaxis(out, 0, axis)


def imresize(img: np.ndarray, scale: float, antialias: bool = True) -> np.ndarray:
    """Resize an HxW or HxWxC image. uint8 in -> uint8 out (rounded); float in -> float64 out."""
    is_uint8 = img.dtype == np.uint8
    x = img.astype(np.float64)
    h, w = x.shape[:2]
    oh, ow = int(np.ceil(h * scale)), int(np.ceil(w * scale))
    # rows first, then columns 
    x = _resize_axis(x, 0, oh, scale, antialias)
    x = _resize_axis(x, 1, ow, scale, antialias)
    if is_uint8:
        return np.clip(np.round(x), 0, 255).astype(np.uint8)
    return x
