"""Build identity-disjoint train/val/test lists.

    python scripts/make_splits.py --list data/tongji_all.txt   --out splits/tongji   --seed 42
    python scripts/make_splits.py --list data/11khands_all.txt --out splits/11khands --seed 42

Subjects (persons) are shuffled with --seed and cut by --ratios, so both
hands of a person always land in the same split. The result is checked
(no subject or palm in two splits, every sample exactly once) before
train.txt, val.txt and test.txt are written to --out (paths + ids only).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from palmrec.data import check_splits, read_list, split_by_identity, write_list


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

    samples = read_list(args.list)
    splits = split_by_identity(samples, tuple(args.ratios), args.seed)
    check_splits(samples, splits)

    for name, part in splits.items():
        write_list(part, args.out / f"{name}.txt")
        n_palms = len({s.palm_id for s in part})
        n_subj = len({s.subject_id for s in part})
        print(f"{name:5s}: {len(part):6d} images, {n_palms:4d} palms, {n_subj:4d} subjects")
    print(f"checked: identity-disjoint, {len(samples)} samples in total; wrote {args.out}")


if __name__ == "__main__":
    main()
