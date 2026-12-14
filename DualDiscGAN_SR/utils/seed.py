"""Seeding helpers. Sample k's randomness depends only on (seed, k)."""
import os
import random

import numpy as np
import torch

# Fixed tags that keep the two random streams separate.
_TAG_PERM = 0x5045524D   # image order for each epoch
_TAG_SAMPLE = 0x53414D50  # crop and flips for each sample


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def rng_for(seed: int, *keys: int) -> np.random.Generator:
    """A numpy random generator seeded by (seed, *keys)."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), *map(int, keys)])))


def epoch_permutation(seed: int, epoch: int, n: int) -> np.ndarray:
    return rng_for(seed, _TAG_PERM, epoch).permutation(n)


def sample_rng(seed: int, k: int) -> np.random.Generator:
    return rng_for(seed, _TAG_SAMPLE, k)
