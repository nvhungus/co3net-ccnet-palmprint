"""Extract 128 x 128 palm ROIs from the 11K Hands palmar photos (task F-18).

    python scripts/extract_roi_11khands.py --root data/11khands
    python scripts/extract_roi_11khands.py --root data/11khands --rewrite-splits splits/11khands

Writes (all inside --root, git-ignored):
  roi/<stem>.png       one grayscale ROI per palmar image, finger side up,
                       right palms mirrored (see src/palmrec/data/roi_11khands.py)
  roi_log.csv          one row per image: status, failure reason, geometry
  roi_mean.png         mean ROI (alignment check)
  roi_samples.png      blurred contact sheet of random ROIs for the reviewer

--rewrite-splits replaces "Hands/<stem>.jpg" by "roi/<stem>.png" in
train/val/test.txt and drops the images whose ROI failed (failure-to-enrol).
Subjects keep their split, so the split stays identity-disjoint.
--compare-tongji prints how the mean ROI correlates with the Tongji mean ROI
(plain and mirrored), the evidence for the mirroring rule.

Correlations are printed twice: "raw" and "lines" (high-pass, the mean minus
its Gaussian blur, sigma 10 px). The raw value is dominated by the lighting,
which is fixed in the camera frame and therefore flips with the mirroring;
the "lines" value compares only the palm-line structure.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter

from palmrec.data import Sample, elevenk_samples, read_list, write_list
from palmrec.data.roi_11khands import DEFAULT_PARAMS, RoiError, extract_roi

ROI_DIR = "roi"
LOG_FIELDS = [
    "imageName", "palm_id", "subject_id", "mirrored", "status", "reason",
    "center_x", "center_y", "radius", "angle_deg", "wrist_side", "finger_px",
    "inside", "threshold",
]  # fmt: skip


def _process(job: tuple[str, str, str, str, str]) -> dict:
    root, out_dir, path, palm_id, subject_id = job
    name = Path(path).name
    mirror = palm_id.endswith("_R")
    row = {
        "imageName": name,
        "palm_id": palm_id,
        "subject_id": subject_id,
        "mirrored": int(mirror),
    }
    try:
        with Image.open(Path(root) / path) as im:
            roi, geom = extract_roi(im, mirror=mirror)
    except RoiError as e:
        return {**row, "status": "fail", "reason": str(e)}
    Image.fromarray(roi).save(Path(out_dir) / f"{Path(name).stem}.png")
    g = geom.as_dict()
    return {
        **row,
        "status": "ok",
        "reason": "",
        "center_x": round(g["center"][0], 1),
        "center_y": round(g["center"][1], 1),
        "radius": round(g["radius"], 1),
        "angle_deg": round(g["angle_deg"], 2),
        "wrist_side": g["wrist_side"],
        "finger_px": g["finger_px"],
        "inside": round(g["inside"], 4),
        "threshold": round(g["threshold"], 4),
    }


def _mean_roi(out_dir: Path, names: list[str]) -> np.ndarray:
    acc = np.zeros((DEFAULT_PARAMS.out_size,) * 2)
    for n in names:
        acc += np.asarray(Image.open(out_dir / f"{Path(n).stem}.png"), dtype=np.float64)
    return acc / max(len(names), 1)


def _to_u8(a: np.ndarray) -> np.ndarray:
    return ((a - a.min()) / (np.ptp(a) + 1e-9) * 255).astype(np.uint8)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def _lines(a: np.ndarray) -> np.ndarray:
    """High-pass image: removes the lighting gradient, keeps the palm lines."""
    return a - gaussian_filter(a, 10)


def _corrs(a: np.ndarray, b: np.ndarray) -> str:
    return f"raw {_corr(a, b):.2f} / lines {_corr(_lines(a), _lines(b)):.2f}"


def rewrite_splits(split_dir: Path, ok: set[str]) -> None:
    for name in ("train", "val", "test"):
        path = split_dir / f"{name}.txt"
        samples = read_list(path)
        kept, dropped = [], 0
        for s in samples:
            if s.path.startswith(f"{ROI_DIR}/"):
                kept.append(s)  # already rewritten
                continue
            stem = Path(s.path).stem
            if stem in ok:
                kept.append(Sample(f"{ROI_DIR}/{stem}.png", s.palm_id, s.subject_id))
            else:
                dropped += 1
        write_list(kept, path)
        per_palm = Counter(s.palm_id for s in kept)
        lost = {s.palm_id for s in samples} - set(per_palm)
        single = sorted(p for p, c in per_palm.items() if c < 2)
        print(
            f"{name:5s}: {len(kept)} kept, {dropped} dropped (FTE); "
            f"palms lost: {len(lost)}, palms with < 2 images: {len(single)}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--root", type=Path, default=Path("data/11khands"))
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--limit", type=int, default=None, help="only the first N images (testing)")
    ap.add_argument("--rewrite-splits", type=Path, default=None, metavar="SPLIT_DIR")
    ap.add_argument("--compare-tongji", type=Path, default=None, metavar="TONGJI_ROOT")
    ap.add_argument("--sheet-size", type=int, default=48, help="ROIs in roi_samples.png")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    samples = elevenk_samples(args.root / "HandInfo.csv", image_root=args.root)
    if args.limit:
        samples = samples[: args.limit]
    out_dir = args.root / ROI_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(str(args.root), str(out_dir), s.path, s.palm_id, s.subject_id) for s in samples]

    print(f"extracting {len(jobs)} palmar ROIs with {args.workers} worker(s) ...")
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as ex:
            rows = list(ex.map(_process, jobs, chunksize=16))
    else:
        rows = [_process(j) for j in jobs]

    with (args.root / "roi_log.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    ok_rows = [r for r in rows if r["status"] == "ok"]
    fails = Counter(r["reason"].split(" (")[0] for r in rows if r["status"] == "fail")
    n = len(rows)
    n_fail = n - len(ok_rows)
    print(f"ok: {len(ok_rows)} / {n}; failure-to-enrol: {n_fail} ({n_fail / n:.2%})")
    for reason, c in fails.most_common():
        print(f"  fail: {reason}: {c}")
    print("wrist side:", dict(Counter(r["wrist_side"] for r in ok_rows)))

    left = [r["imageName"] for r in ok_rows if not r["mirrored"]]
    right = [r["imageName"] for r in ok_rows if r["mirrored"]]
    m_left, m_right = _mean_roi(out_dir, left), _mean_roi(out_dir, right)
    Image.fromarray(_to_u8((m_left + m_right) / 2)).save(args.root / "roi_mean.png")
    print(f"mean ROI: left vs mirrored-right correlation {_corrs(m_left, m_right)}")

    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(ok_rows), min(args.sheet_size, len(ok_rows)), replace=False)
    tiles = [
        Image.open(out_dir / f"{Path(ok_rows[i]['imageName']).stem}.png")
        .filter(ImageFilter.GaussianBlur(2))
        .resize((96, 96))
        for i in sorted(pick)
    ]
    cols = 8
    sheet = Image.new("L", (cols * 98, ((len(tiles) + cols - 1) // cols) * 98), 255)
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * 98, (k // cols) * 98))
    sheet.save(args.root / "roi_samples.png")
    print(f"wrote {out_dir}, roi_log.csv, roi_mean.png, roi_samples.png under {args.root}")

    if args.compare_tongji:
        t = np.zeros((128, 128))
        files = sorted((args.compare_tongji).glob("session*/*.bmp"))[::5]
        for p in files:
            t += np.asarray(Image.open(p), dtype=np.float64)
        t /= max(len(files), 1)
        for label, m in (("left (as is)", m_left), ("right (mirrored)", m_right)):
            print(
                f"Tongji mean vs 11K {label}: plain {_corrs(m, t)}; "
                f"Tongji mirrored {_corrs(m, t[:, ::-1])}"
            )

    if args.rewrite_splits:
        rewrite_splits(args.rewrite_splits, {Path(r["imageName"]).stem for r in ok_rows})
    return 0


if __name__ == "__main__":
    sys.exit(main())
