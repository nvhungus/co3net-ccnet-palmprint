"""Check that a dataset is in place before training.

Datasets are downloaded by hand from their official sources (see
data/README.md: Tongji and 11K Hands are public downloads), so this
script only verifies the folder and counts images.

    python scripts/prepare_data.py --dataset tongji --root data/tongji
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

IMAGE_EXT = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}

# Image counts as reported in the CO3Net / CCNet papers (Sec. IV-A).
EXPECTED = {
    "tongji": 12000,
    "polyu": 7752,
    "iitd": 2601,
    "11khands": 11076,  # all images; 5,396 are palmar (see data/README.md)
    "multispectral": 6000,  # per spectrum
}


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", required=True, choices=sorted(EXPECTED))
    ap.add_argument("--root", required=True, type=Path)
    args = ap.parse_args()

    if not args.root.is_dir():
        print(f"[error] {args.root} does not exist. See data/README.md.")
        return 1

    images = [p for p in args.root.rglob("*") if p.suffix.lower() in IMAGE_EXT]
    expected = EXPECTED[args.dataset]
    print(f"{args.dataset}: found {len(images)} images under {args.root} (paper: {expected})")
    if len(images) != expected:
        print("[warn] count differs from the paper -- check the extraction / spectrum folder.")

    # TODO(owner): write data/<dataset>_all.txt in the format expected by
    # scripts/make_splits.py ("<path> <palm_id> [<subject_id>]"). The palm id
    # must be parsed from the dataset's file naming -- document the rule here.
    return 0


if __name__ == "__main__":
    sys.exit(main())
