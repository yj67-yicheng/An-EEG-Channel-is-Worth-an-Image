"""Shared training utilities for pretrain.py and finetune.py."""
from __future__ import annotations
import math
import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Deterministic seeding, matching the CBraMod recipe.

    Seeds torch (CPU + all CUDA devices), numpy, and python RNGs, and enables
    cuDNN determinism. Intentionally does NOT enable ``cudnn.benchmark`` (whose
    autotuner is nondeterministic) and does NOT call
    ``torch.use_deterministic_algorithms`` (strict bit-exact mode, slower and can
    raise on ops without a deterministic kernel). The same seed is used on every
    DDP rank so model replicas initialise identically.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn`` that seeds numpy/python in each worker.

    PyTorch seeds each worker's torch RNG from the base seed, but leaves numpy and
    python ``random`` to chance (historically every worker shared one numpy seed).
    Derive both from torch's per-worker seed so any future in-worker augmentation
    stays reproducible and decorrelated across workers.
    """
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def cosine_lr(
    step: int,
    total: int,
    warmup: int,
    base_lr: float,
    min_lr: float = 0.0,
) -> float:
    """Linear warmup then cosine decay."""
    if step < warmup:
        return base_lr * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))
