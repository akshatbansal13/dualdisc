"""Load VGG-19 and LPIPS weights after checking their SHA-256."""
import hashlib
import os
import warnings

import torch

VGG19 = {"url": "https://download.pytorch.org/models/vgg19-dcbb9e9d.pth",
         "sha256": "dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44", "size": 574673361}
ALEXNET = {"url": "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
           "sha256": "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02", "size": 244408911}
LPIPS_ALEX_LINEAR = {"resource": ("weights", "v0.1", "alex.pth"),
                     "sha256": "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0", "size": 6009}


class PretrainedWeightsError(RuntimeError):
    """A weight file has the wrong SHA-256."""


def hub_path(spec):
    """Where torchvision caches this file."""
    return os.path.join(torch.hub.get_dir(), "checkpoints", os.path.basename(spec["url"]))


def lpips_linear_path():
    import lpips
    return os.path.join(os.path.dirname(lpips.__file__), *LPIPS_ALEX_LINEAR["resource"])


def check_sha256(path, spec):
    """Download the file if missing, then check its SHA-256."""
    if not os.path.exists(path) and "url" in spec:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.hub.download_url_to_file(spec["url"], path, progress=False)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != spec["sha256"]:
        raise PretrainedWeightsError(f"{path}: SHA-256 {h.hexdigest()} != pinned {spec['sha256']}; "
                                     "NOT loaded (left as it is; delete it to download it again)")


def vgg19_imagenet():
    from torchvision.models import VGG19_Weights, vgg19
    check_sha256(hub_path(VGG19), VGG19)
    return vgg19(weights=VGG19_Weights.IMAGENET1K_V1)


def lpips_alex():
    import lpips
    check_sha256(hub_path(ALEXNET), ALEXNET)
    check_sha256(lpips_linear_path(), LPIPS_ALEX_LINEAR)
    with warnings.catch_warnings():   # hide an old-API warning from lpips
        warnings.filterwarnings("ignore", category=UserWarning, module="torchvision")
        return lpips.LPIPS(net="alex", version="0.1", verbose=False).eval()
