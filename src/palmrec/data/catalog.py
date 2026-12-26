"""Build the full sample list of each dataset from its file naming / metadata.

The result is a list of :class:`~palmrec.data.splits.Sample` that
``scripts/prepare_data.py --write-list`` writes to ``data/<dataset>_all.txt``
and that ``scripts/make_splits.py`` cuts into identity-disjoint splits.
Paths are relative to the dataset root (``data/tongji``, ``data/11khands``).

Tongji Contactless Palmprint (ROI release)
------------------------------------------
* Files: ``session1/NNNNN.bmp`` and ``session2/NNNNN.bmp``, ``NNNNN`` =
  ``00001`` ... ``06000`` in each session (12,000 images).
* Palm id = ``(NNNNN - 1) // 10`` -> 0 ... 599: ten consecutive files per
  palm and session; the same ``NNNNN`` in both sessions is the same palm.
  This is the rule of the official ``data/genText.py``.
* Subject (person) id = ``palm_id // 2`` -> 0 ... 299: palms ``2k`` and
  ``2k + 1`` are the two hands of one person. Not stated by the dataset
  page; it is implied by the official ``genText.py`` (commented-out
  ``userID % 2`` filter for a right-hand list) and supported by our check on
  the images (see ``splits/README.md``).
* Session = folder name (``session1`` / ``session2``), see :func:`tongji_session`.

11K Hands (palmar images only)
------------------------------
* Metadata ``HandInfo.csv``: one row per image with ``id`` (subject),
  ``aspectOfHand`` (``palmar left``, ``palmar right``, ``dorsal ...``) and
  ``imageName``; the images are ``Hands/<imageName>``.
* Only ``palmar *`` rows are kept (5,396 images).
* Palm id = ``<id>_L`` or ``<id>_R`` (375 palms); subject id = ``id`` (189).
* Single session. The paths point to the original full-hand photos; the ROI
  extraction (task F-18) writes one ROI per image with the same file stem.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

from .splits import Sample

TONGJI_SESSIONS = ("session1", "session2")
TONGJI_IMAGES_PER_SESSION = 6000
TONGJI_IMAGES_PER_PALM_SESSION = 10
_TONGJI_NAME = re.compile(r"^(session[12])/(\d{5})\.bmp$")

ELEVENK_PALMAR = {"palmar left": "L", "palmar right": "R"}
ELEVENK_IMAGE_DIR = "Hands"


def parse_tongji_path(rel_path: str) -> tuple[int, int, int]:
    """Return ``(palm_id, subject_id, session)`` for ``session{1,2}/NNNNN.bmp``."""
    m = _TONGJI_NAME.match(rel_path.replace("\\", "/"))
    if m is None:
        raise ValueError(f"not a Tongji ROI path (expected session{{1,2}}/NNNNN.bmp): {rel_path}")
    number = int(m.group(2))
    if not 1 <= number <= TONGJI_IMAGES_PER_SESSION:
        raise ValueError(f"Tongji image number out of range 1..6000: {rel_path}")
    palm = (number - 1) // TONGJI_IMAGES_PER_PALM_SESSION
    return palm, palm // 2, int(m.group(1)[-1])


def tongji_session(rel_path: str) -> int:
    """Session (1 or 2) of a Tongji list path; used to pick enrolment / probe images."""
    return parse_tongji_path(rel_path)[2]


def tongji_samples(root: str | Path) -> list[Sample]:
    """List every Tongji ROI under ``root`` and check the dataset is complete.

    Raises ``ValueError`` if a file is missing, unexpected or misnamed, so a
    broken extraction is caught before any split is written.
    """
    root = Path(root)
    found = sorted(
        p.relative_to(root).as_posix()
        for session in TONGJI_SESSIONS
        if (root / session).is_dir()
        for p in (root / session).iterdir()
        if p.is_file()
    )
    expected = {
        f"{s}/{n:05d}.bmp" for s in TONGJI_SESSIONS for n in range(1, TONGJI_IMAGES_PER_SESSION + 1)
    }
    missing = sorted(expected - set(found))
    extra = sorted(set(found) - expected)
    if missing or extra:
        raise ValueError(
            f"{root}: {len(missing)} missing Tongji file(s) {missing[:3]}, "
            f"{len(extra)} unexpected file(s) {extra[:3]}. See data/README.md."
        )
    samples = []
    for rel in found:
        palm, subject, _ = parse_tongji_path(rel)
        samples.append(Sample(rel, f"{palm:03d}", f"{subject:03d}"))
    return samples


def elevenk_samples(csv_path: str | Path, image_root: str | Path | None = None) -> list[Sample]:
    """List the palmar images of 11K Hands from ``HandInfo.csv``.

    If ``image_root`` is given, every listed image must exist under it.
    """
    csv_path = Path(csv_path)
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    required = {"id", "aspectOfHand", "imageName"}
    if not rows or not required <= set(rows[0]):
        raise ValueError(f"{csv_path}: expected columns {sorted(required)}")

    samples = []
    for i, row in enumerate(rows, 2):  # line 1 is the header
        aspect = row["aspectOfHand"].strip()
        if aspect not in ELEVENK_PALMAR:
            if not aspect.startswith("dorsal"):
                raise ValueError(f"{csv_path}:{i}: unknown aspectOfHand {aspect!r}")
            continue
        subject = row["id"].strip()
        name = row["imageName"].strip()
        if not subject or not name:
            raise ValueError(f"{csv_path}:{i}: empty id or imageName")
        samples.append(
            Sample(f"{ELEVENK_IMAGE_DIR}/{name}", f"{subject}_{ELEVENK_PALMAR[aspect]}", subject)
        )

    dup = [p for p, c in Counter(s.path for s in samples).items() if c > 1]
    if dup:
        raise ValueError(f"{csv_path}: duplicated image names {dup[:3]}")
    if image_root is not None:
        missing = [s.path for s in samples if not (Path(image_root) / s.path).is_file()]
        if missing:
            raise ValueError(f"{image_root}: {len(missing)} listed image(s) missing {missing[:3]}")
    return sorted(samples, key=lambda s: s.path)
