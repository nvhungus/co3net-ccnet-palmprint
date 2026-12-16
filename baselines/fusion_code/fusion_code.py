"""Fusion Code baseline (Handbook of Biometrics, ch. 9). See README.md.

TODO(owner): implement encode() and match(), then a CLI that scores the
test split and writes an .npz for scripts/evaluate.py.
"""

from __future__ import annotations

import numpy as np


def encode(roi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (2-bit phase code, validity mask) of a palmprint ROI."""
    raise NotImplementedError


def match(code_a, mask_a, code_b, mask_b, max_shift: int = 2) -> float:
    """Minimum masked normalised Hamming distance over +-max_shift translations."""
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError
