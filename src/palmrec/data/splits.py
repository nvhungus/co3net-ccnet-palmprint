"""Identity-disjoint train / val / test splits.

The official CO3Net/CCNet protocol trains on session 1 and tests on session 2
of the *same* palms (closed set). Seminar 2 requires that train and test do
not share identities and that the decision threshold is chosen on a separate
set, so we split by identity instead:

* ``train`` identities -> learn the network,
* ``val``   identities -> model selection + decision threshold,
* ``test``  identities -> final numbers only.

List file format (one sample per line, whitespace separated)::

    <relative/path/to/image> <palm_id> [<subject_id>]

``subject_id`` is optional. Give it when one person contributes two palms
(left + right hand), so both hands land in the same split.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Sample:
    path: str
    palm_id: str
    subject_id: str


def read_list(path: str | Path) -> list[Sample]:
    samples = []
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            parts = line.split()
            if not parts or parts[0].startswith("#"):
                continue
            if len(parts) not in (2, 3):
                raise ValueError(f"{path}:{lineno}: expected 2 or 3 columns, got {len(parts)}")
            subject = parts[2] if len(parts) == 3 else parts[1]
            samples.append(Sample(parts[0], parts[1], subject))
    if not samples:
        raise ValueError(f"{path}: no samples")
    return samples


def write_list(samples: list[Sample], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for s in samples:
            f.write(f"{s.path} {s.palm_id} {s.subject_id}\n")


def split_by_identity(
    samples: list[Sample],
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 42,
) -> dict[str, list[Sample]]:
    """Shuffle *subjects* with a fixed seed and cut them by ``ratios``.

    Every sample of a subject goes to exactly one split, so no palm (and no
    person) appears in two splits.
    """
    if len(ratios) != 3 or any(r < 0 for r in ratios) or abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("ratios must be three non-negative numbers summing to 1")

    by_subject: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        by_subject[s.subject_id].append(s)

    subjects = sorted(by_subject)
    random.Random(seed).shuffle(subjects)
    n = len(subjects)
    n_train = round(ratios[0] * n)
    n_val = round(ratios[1] * n)
    groups = {
        "train": subjects[:n_train],
        "val": subjects[n_train : n_train + n_val],
        "test": subjects[n_train + n_val :],
    }
    return {
        name: sorted((s for subj in subj_ids for s in by_subject[subj]), key=lambda s: s.path)
        for name, subj_ids in groups.items()
    }


def check_splits(samples: list[Sample], splits: dict[str, list[Sample]]) -> None:
    """Raise ``ValueError`` unless ``splits`` is a valid identity-disjoint partition.

    Checks that every palm belongs to one subject, that no subject or palm is
    shared by two splits, and that the splits together hold every sample once.
    """
    palm_owner: dict[str, str] = {}
    for s in samples:
        if palm_owner.setdefault(s.palm_id, s.subject_id) != s.subject_id:
            raise ValueError(f"palm {s.palm_id} belongs to two subjects")

    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            for attr in ("subject_id", "palm_id"):
                shared = {getattr(s, attr) for s in splits[a]} & {
                    getattr(s, attr) for s in splits[b]
                }
                if shared:
                    raise ValueError(f"{attr} shared by {a} and {b}: {sorted(shared)[:3]}")

    together = sorted((s for v in splits.values() for s in v), key=lambda s: s.path)
    if together != sorted(samples, key=lambda s: s.path):
        raise ValueError("splits do not contain every sample exactly once")
