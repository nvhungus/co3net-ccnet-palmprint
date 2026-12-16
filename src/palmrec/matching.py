"""Matching: embedding pairs -> distance in [0, 1].

Both papers compare L2-normalised embeddings with
``d = arccos(cos_sim) / pi`` (0 = identical). Use
``palmrec.metrics`` with ``is_distance=True`` on these scores.

TODO(owner): implement and check against the official getEER.py / inference.py.
"""

from __future__ import annotations

import numpy as np


def angular_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise distance matrix between rows of ``a`` (N, D) and ``b`` (M, D)."""
    raise NotImplementedError


def genuine_impostor_scores(dist: np.ndarray, labels_a, labels_b) -> tuple[np.ndarray, np.ndarray]:
    """Split a distance matrix into genuine and impostor score arrays."""
    raise NotImplementedError
