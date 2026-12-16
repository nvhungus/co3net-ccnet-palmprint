"""Biometric verification metrics: FAR/FRR, EER, TAR@FAR, ROC/DET, d'.

Conventions
-----------
* Inputs are two 1-D arrays of comparison scores: ``genuine`` (same palm)
  and ``impostor`` (different palms).
* By default a score is a **similarity**: a comparison is *accepted* when
  ``score >= threshold``. Pass ``is_distance=True`` for distances such as
  ``arccos(cos)/pi`` (accepted when ``distance <= threshold``); thresholds are
  then returned in the distance scale as well.
* FAR = accepted impostors / all impostors,
  FRR = rejected genuines / all genuines, TAR = 1 - FRR.

Protocol reminder (Seminar 2): choose the operating threshold on the
**validation** split (``threshold_at_far`` / ``eer``) and report FAR/FRR on the
**test** split with ``rates_at_threshold``; never tune it on the test split.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np


@dataclass
class ErrorCurve:
    """FAR/FRR for every candidate threshold (thresholds ascending in the
    similarity scale)."""

    thresholds: np.ndarray
    far: np.ndarray
    frr: np.ndarray

    @property
    def tar(self) -> np.ndarray:
        return 1.0 - self.frr


def _as_similarity(genuine, impostor, is_distance: bool):
    g = np.asarray(genuine, dtype=np.float64).ravel()
    i = np.asarray(impostor, dtype=np.float64).ravel()
    if g.size == 0 or i.size == 0:
        raise ValueError("genuine and impostor scores must both be non-empty")
    if not (np.all(np.isfinite(g)) and np.all(np.isfinite(i))):
        raise ValueError("scores must be finite")
    return (-g, -i) if is_distance else (g, i)


def _to_output_scale(t: float, is_distance: bool) -> float:
    return -t if is_distance else t


def error_curve(genuine, impostor, is_distance: bool = False) -> ErrorCurve:
    """FAR and FRR at every distinct score value (plus +inf, where FAR=0)."""
    g, i = _as_similarity(genuine, impostor, is_distance)
    g.sort()
    i.sort()
    thr = np.unique(np.concatenate([g, i]))
    thr = np.append(thr, np.inf)
    frr = np.searchsorted(g, thr, side="left") / g.size  # genuine < t
    far = (i.size - np.searchsorted(i, thr, side="left")) / i.size  # impostor >= t
    return ErrorCurve(thresholds=thr, far=far, frr=frr)


def eer(genuine, impostor, is_distance: bool = False) -> tuple[float, float]:
    """Equal error rate and the threshold where FAR = FRR (linear
    interpolation between the two neighbouring thresholds).

    Returns:
        (eer, threshold) with eer in [0, 1].
    """
    c = error_curve(genuine, impostor, is_distance)
    d = c.far - c.frr  # decreasing from >= 0 to <= 0
    k = int(np.argmax(d <= 0))
    if k == 0:
        return float((c.far[0] + c.frr[0]) / 2), _to_output_scale(
            float(c.thresholds[0]), is_distance
        )
    w = d[k - 1] / (d[k - 1] - d[k])
    rate = c.far[k - 1] + w * (c.far[k] - c.far[k - 1])
    t0, t1 = c.thresholds[k - 1], c.thresholds[k]
    t = t0 + w * (t1 - t0) if np.isfinite(t1) else t0
    return float(rate), _to_output_scale(float(t), is_distance)


def threshold_at_far(impostor, far_target: float, is_distance: bool = False) -> float:
    """Most permissive threshold whose FAR on these impostors is <= far_target.

    Use it on the validation split, then apply the threshold to the test split.
    """
    if not 0.0 <= far_target <= 1.0:
        raise ValueError("far_target must be in [0, 1]")
    i = np.asarray(impostor, dtype=np.float64).ravel()
    if is_distance:
        i = -i
    i = np.sort(i)
    candidates = np.append(np.unique(i), np.inf)
    far = (i.size - np.searchsorted(i, candidates, side="left")) / i.size
    t = float(candidates[int(np.argmax(far <= far_target))])
    return _to_output_scale(t, is_distance)


def rates_at_threshold(genuine, impostor, threshold: float, is_distance: bool = False) -> dict:
    """FAR, FRR and TAR of a fixed threshold (e.g. one chosen on validation)."""
    g, i = _as_similarity(genuine, impostor, is_distance)
    t = -threshold if is_distance else threshold
    far = float(np.mean(i >= t))
    frr = float(np.mean(g < t))
    return {"far": far, "frr": frr, "tar": 1.0 - frr}


def tar_at_far(
    genuine, impostor, far_target: float, is_distance: bool = False
) -> tuple[float, float]:
    """TAR at the most permissive threshold with FAR <= far_target, measured
    on the *same* scores (a reporting metric, not a way to pick a threshold).

    Returns:
        (tar, threshold)
    """
    t = threshold_at_far(impostor, far_target, is_distance)
    return rates_at_threshold(genuine, impostor, t, is_distance)["tar"], t


def d_prime(genuine, impostor) -> float:
    """Decidability index d' = |mu_g - mu_i| / sqrt((var_g + var_i) / 2)."""
    g = np.asarray(genuine, dtype=np.float64)
    i = np.asarray(impostor, dtype=np.float64)
    return float(abs(g.mean() - i.mean()) / np.sqrt((g.var() + i.var()) / 2))


def summary(genuine, impostor, far_targets=(1e-2, 1e-3, 1e-4), is_distance: bool = False) -> dict:
    """All headline numbers in one dict (rates in [0, 1])."""
    e, t = eer(genuine, impostor, is_distance)
    out = {
        "n_genuine": int(np.size(genuine)),
        "n_impostor": int(np.size(impostor)),
        "eer": e,
        "eer_threshold": t,
        "d_prime": d_prime(genuine, impostor),
    }
    for f in far_targets:
        out[f"tar@far={f:g}"] = tar_at_far(genuine, impostor, f, is_distance)[0]
    return out


# ----------------------------------------------------------------------------
# Plots (matplotlib is imported lazily so the metrics work without it)
# ----------------------------------------------------------------------------


def plot_roc(curves: dict[str, ErrorCurve], path: str, log_far: bool = True) -> None:
    """ROC: TAR vs FAR, one line per method."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 4))
    for name, c in curves.items():
        m = c.far > 0 if log_far else slice(None)
        ax.plot(c.far[m], c.tar[m], label=name)
    if log_far:
        ax.set_xscale("log")
    ax.set_xlabel("FAR")
    ax.set_ylabel("TAR (= 1 - FRR)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_det(curves: dict[str, ErrorCurve], path: str, lo: float = 1e-5, hi: float = 0.5) -> None:
    """DET: FRR vs FAR on normal-deviate (probit) axes, both limited to
    [lo, hi]. Points where FAR or FRR is 0 cannot be drawn on probit axes
    and are dropped."""
    import matplotlib.pyplot as plt

    probit = np.vectorize(NormalDist().inv_cdf)
    ticks = np.array([1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5])
    ticks = ticks[(ticks >= lo) & (ticks <= hi)]
    labels = [f"{100 * t:g}" for t in ticks]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    for name, c in curves.items():
        m = (c.far > 0) & (c.frr > 0) & (c.far < 1) & (c.frr < 1)
        ax.plot(probit(c.far[m]), probit(c.frr[m]), label=name)
    ax.set_xticks(probit(ticks), labels)
    ax.set_yticks(probit(ticks), labels)
    ax.set_xlim(probit(lo), probit(hi))
    ax.set_ylim(probit(lo), probit(hi))
    ax.set_xlabel("FAR (%)")
    ax.set_ylabel("FRR (%)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
