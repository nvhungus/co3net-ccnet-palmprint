"""Build identity-disjoint train/val/test lists.

    python scripts/make_splits.py --list data/tongji_all.txt --out splits/tongji --seed 42

Writes train.txt, val.txt, test.txt (paths + ids only, no images) to --out.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from palmrec.data import read_list, split_by_identity, write_list


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--list", required=True, type=Path, help="all samples: '<path> <palm_id> [<subject_id>]'"
    )
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument(
        "--ratios", nargs=3, type=float, default=(0.6, 0.2, 0.2), metavar=("TRAIN", "VAL", "TEST")
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    splits = split_by_identity(read_list(args.list), tuple(args.ratios), args.seed)
    for name, samples in splits.items():
        write_list(samples, args.out / f"{name}.txt")
        n_palms = len({s.palm_id for s in samples})
        n_subj = len({s.subject_id for s in samples})
        print(f"{name:5s}: {len(samples):6d} images, {n_palms:4d} palms, {n_subj:4d} subjects")


if __name__ == "__main__":
    main()
