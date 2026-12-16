"""Compute verification metrics from saved scores.

Score files are .npz with two arrays, ``genuine`` and ``impostor``
(arccos/pi distances by default).

    # threshold chosen on validation, applied to test
    python scripts/evaluate.py --scores results/x/scores_test.npz \
        --threshold-from results/x/scores_val.npz --far 1e-3 1e-4 --plot results/x

TODO(owner): add a mode that loads a checkpoint, embeds the test split and
writes the .npz (enrolment = session 1, probe = session 2 of test identities).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from palmrec import metrics


def load_scores(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as z:
        return z["genuine"], z["impostor"]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--scores", required=True, type=Path)
    ap.add_argument("--threshold-from", type=Path, help="validation scores used to pick thresholds")
    ap.add_argument("--far", nargs="+", type=float, default=[1e-2, 1e-3, 1e-4])
    ap.add_argument(
        "--similarity", action="store_true", help="scores are similarities (default: distances)"
    )
    ap.add_argument("--plot", type=Path, help="directory for roc.png / det.png")
    ap.add_argument("--name", default="model", help="legend label")
    args = ap.parse_args()

    is_dist = not args.similarity
    g, i = load_scores(args.scores)
    report = {"test": metrics.summary(g, i, args.far, is_distance=is_dist)}

    if args.threshold_from:
        vg, vi = load_scores(args.threshold_from)
        val_eer, val_eer_thr = metrics.eer(vg, vi, is_distance=is_dist)
        ops = {"eer_threshold_from_val": val_eer_thr}
        for f in args.far:
            ops[f"far={f:g}_threshold_from_val"] = metrics.threshold_at_far(
                vi, f, is_distance=is_dist
            )
        report["val_eer"] = val_eer
        report["operating_points_on_test"] = {
            name: {"threshold": t, **metrics.rates_at_threshold(g, i, t, is_distance=is_dist)}
            for name, t in ops.items()
        }

    print(json.dumps(report, indent=2))

    if args.plot:
        args.plot.mkdir(parents=True, exist_ok=True)
        curve = {args.name: metrics.error_curve(g, i, is_distance=is_dist)}
        metrics.plot_roc(curve, str(args.plot / "roc.png"))
        metrics.plot_det(curve, str(args.plot / "det.png"))
        (args.plot / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
