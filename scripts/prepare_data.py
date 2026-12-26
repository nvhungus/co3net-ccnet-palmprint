"""Check that a dataset is in place and write its full sample list.

Datasets are downloaded by hand from their official sources (see
data/README.md: Tongji and 11K Hands are public downloads). This script
counts the images and, with --write-list, writes data/<dataset>_all.txt
("<path> <palm_id> <subject_id>", paths relative to --root) for
scripts/make_splits.py. The file-naming rules are documented in
src/palmrec/data/catalog.py.

    python scripts/prepare_data.py --dataset tongji   --root data/tongji   --write-list
    python scripts/prepare_data.py --dataset 11khands --root data/11khands --write-list
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from palmrec.data import elevenk_samples, tongji_samples, write_list

IMAGE_EXT = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}

# Image files expected under --root: Tongji / PolyU / IITD / Multispectral as
# reported in the CO3Net / CCNet papers (Sec. IV-A); 11K Hands as downloaded.
EXPECTED_FILES = {
    "tongji": 12000,
    "polyu": 7752,
    "iitd": 2601,
    "11khands": 11076,  # all images; only the 5,396 palmar ones are listed
    "multispectral": 6000,  # per spectrum
}

# (images, palms, subjects) in the written list. Tongji: 300 people x 2 hands
# x 2 sessions x 10 images. 11K Hands: palmar images of HandInfo.csv.
EXPECTED_LIST = {
    "tongji": (12000, 600, 300),
    "11khands": (5396, 375, 189),
}

# Sub-folder holding the downloaded images, when other files (e.g. the ROIs
# written by scripts/extract_roi_11khands.py) live under the same --root.
IMAGE_SUBDIR = {"11khands": "Hands"}


def build_list(dataset: str, root: Path):
    if dataset == "tongji":
        return tongji_samples(root)
    if dataset == "11khands":
        return elevenk_samples(root / "HandInfo.csv", image_root=root)
    raise ValueError(f"--write-list is not implemented for {dataset!r}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", required=True, choices=sorted(EXPECTED_FILES))
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument(
        "--write-list",
        action="store_true",
        help=f"write the full sample list (datasets: {', '.join(sorted(EXPECTED_LIST))})",
    )
    ap.add_argument(
        "--out", type=Path, default=None, help="list path (default: data/<dataset>_all.txt)"
    )
    args = ap.parse_args()

    if not args.root.is_dir():
        print(f"[error] {args.root} does not exist. See data/README.md.")
        return 1

    image_dir = args.root / IMAGE_SUBDIR.get(args.dataset, "")
    images = [p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXT]
    expected = EXPECTED_FILES[args.dataset]
    print(f"{args.dataset}: found {len(images)} images under {image_dir} (expected: {expected})")
    if len(images) != expected:
        print("[warn] count differs from the expected one -- check the extraction.")

    if not args.write_list:
        return 0
    if args.dataset not in EXPECTED_LIST:
        print(f"[error] --write-list is not implemented for {args.dataset}")
        return 1

    try:
        samples = build_list(args.dataset, args.root)
    except (OSError, ValueError) as e:
        print(f"[error] {e}")
        return 1
    counts = (
        len(samples),
        len({s.palm_id for s in samples}),
        len({s.subject_id for s in samples}),
    )
    print(f"list: {counts[0]} images, {counts[1]} palms, {counts[2]} subjects")
    if counts != EXPECTED_LIST[args.dataset]:
        print(f"[error] expected {EXPECTED_LIST[args.dataset]} (images, palms, subjects)")
        return 1

    out = args.out or Path("data") / f"{args.dataset}_all.txt"
    write_list(samples, out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
