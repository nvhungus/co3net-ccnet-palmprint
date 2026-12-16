"""Reproducibility helpers: one call fixes every random number generator."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and (if installed) PyTorch.

    Args:
        seed: the seed written in the config (default 42).
        deterministic: also force deterministic cuDNN kernels. Slower, but two
            runs with the same seed give the same numbers on the same machine.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:  # metrics/splits can run without torch
        return

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        # Needed by some CUDA ops when deterministic algorithms are enforced.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """``worker_init_fn`` for ``torch.utils.data.DataLoader``.

    Usage::

        g = torch.Generator()
        g.manual_seed(cfg["seed"])
        DataLoader(ds, worker_init_fn=seed_worker, generator=g, ...)
    """
    import torch

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
