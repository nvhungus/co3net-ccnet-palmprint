"""Dataset list builders, tested on fake file names only (no biometric data)."""

import pytest

from palmrec.data import (
    Sample,
    check_splits,
    elevenk_samples,
    parse_tongji_path,
    split_by_identity,
    tongji_samples,
    tongji_session,
)

# --- Tongji -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("session1/00001.bmp", (0, 0, 1)),  # first palm, first person
        ("session1/00010.bmp", (0, 0, 1)),  # 10 images per palm and session
        ("session1/00011.bmp", (1, 0, 1)),  # palm 1 = other hand of person 0
        ("session1/00021.bmp", (2, 1, 1)),  # palm 2 = person 1
        ("session2/00001.bmp", (0, 0, 2)),  # same number in session 2 = same palm
        ("session2/06000.bmp", (599, 299, 2)),  # last palm, last person
        ("session1\\00011.bmp", (1, 0, 1)),  # Windows separator
    ],
)
def test_parse_tongji_path(path, expected):
    assert parse_tongji_path(path) == expected


@pytest.mark.parametrize(
    "path",
    [
        "session3/00001.bmp",
        "session1/00000.bmp",
        "session1/06001.bmp",
        "session1/1.bmp",
        "session1/00001.jpg",
        "00001.bmp",
    ],
)
def test_parse_tongji_path_rejects(path):
    with pytest.raises(ValueError):
        parse_tongji_path(path)


def test_tongji_session():
    assert tongji_session("session1/00042.bmp") == 1
    assert tongji_session("session2/00042.bmp") == 2


def _fake_tongji(root):
    for s in ("session1", "session2"):
        (root / s).mkdir(parents=True)
        for n in range(1, 6001):
            (root / s / f"{n:05d}.bmp").touch()
    return root


@pytest.fixture(scope="module")
def fake_tongji(tmp_path_factory):
    """12,000 empty files with the Tongji names, shared by the read-only tests."""
    return _fake_tongji(tmp_path_factory.mktemp("tongji"))


def test_tongji_samples_complete(fake_tongji):
    samples = tongji_samples(fake_tongji)
    assert len(samples) == 12000
    assert len({s.palm_id for s in samples}) == 600
    assert len({s.subject_id for s in samples}) == 300
    assert samples[0] == Sample("session1/00001.bmp", "000", "000")
    assert Sample("session2/00011.bmp", "001", "000") in samples
    # 20 images per palm, 40 per person
    per_palm = {}
    for s in samples:
        per_palm[s.palm_id] = per_palm.get(s.palm_id, 0) + 1
    assert set(per_palm.values()) == {20}


def test_tongji_samples_detects_missing_and_extra(tmp_path):
    _fake_tongji(tmp_path)
    (tmp_path / "session2" / "00500.bmp").unlink()
    with pytest.raises(ValueError, match="1 missing"):
        tongji_samples(tmp_path)
    (tmp_path / "session2" / "00500.bmp").touch()
    (tmp_path / "session1" / "Thumbs.db").touch()
    with pytest.raises(ValueError, match="1 unexpected"):
        tongji_samples(tmp_path)


# --- 11K Hands --------------------------------------------------------------

_HEADER = "id,age,gender,skinColor,accessories,nailPolish,aspectOfHand,imageName,irregularities\n"


def _write_csv(path, rows):
    lines = [f'"{sid}",27,"male","fair",0,0,"{aspect}","{name}",0\n' for sid, aspect, name in rows]
    path.write_text(_HEADER + "".join(lines), encoding="utf-8")


def test_elevenk_keeps_palmar_only(tmp_path):
    csv_path = tmp_path / "HandInfo.csv"
    _write_csv(
        csv_path,
        [
            ("0000000", "dorsal right", "Hand_0000002.jpg"),
            ("0000000", "palmar right", "Hand_0000003.jpg"),
            ("0000000", "palmar left", "Hand_0000004.jpg"),
            ("0000001", "palmar left", "Hand_0000005.jpg"),
            ("0000001", "dorsal left", "Hand_0000006.jpg"),
        ],
    )
    samples = elevenk_samples(csv_path)
    assert samples == [
        Sample("Hands/Hand_0000003.jpg", "0000000_R", "0000000"),
        Sample("Hands/Hand_0000004.jpg", "0000000_L", "0000000"),
        Sample("Hands/Hand_0000005.jpg", "0000001_L", "0000001"),
    ]


def test_elevenk_checks_files_and_values(tmp_path):
    csv_path = tmp_path / "HandInfo.csv"
    _write_csv(csv_path, [("0000000", "palmar right", "Hand_0000003.jpg")])
    (tmp_path / "Hands").mkdir()
    with pytest.raises(ValueError, match="missing"):
        elevenk_samples(csv_path, image_root=tmp_path)
    (tmp_path / "Hands" / "Hand_0000003.jpg").touch()
    assert len(elevenk_samples(csv_path, image_root=tmp_path)) == 1

    _write_csv(csv_path, [("0000000", "palmar middle", "Hand_0000003.jpg")])
    with pytest.raises(ValueError, match="unknown aspectOfHand"):
        elevenk_samples(csv_path)

    _write_csv(
        csv_path,
        [("0000000", "palmar right", "Hand_1.jpg"), ("0000000", "palmar left", "Hand_1.jpg")],
    )
    with pytest.raises(ValueError, match="duplicated"):
        elevenk_samples(csv_path)


# --- split checks -----------------------------------------------------------


def test_both_hands_of_a_person_stay_together(fake_tongji):
    samples = tongji_samples(fake_tongji)
    splits = split_by_identity(samples, (0.6, 0.2, 0.2), seed=42)
    check_splits(samples, splits)
    for part in splits.values():
        palms = {s.palm_id for s in part}
        for p in palms:  # palm 2k and 2k+1 are in the same split
            partner = int(p) ^ 1
            assert f"{partner:03d}" in palms


def test_check_splits_catches_leaks():
    a = Sample("a.bmp", "p1", "s1")
    b = Sample("b.bmp", "p2", "s2")
    c = Sample("c.bmp", "p2", "s2")
    with pytest.raises(ValueError, match="subject_id shared"):
        check_splits([a, b, c], {"train": [a, b], "val": [c], "test": []})
    with pytest.raises(ValueError, match="exactly once"):
        check_splits([a, b, c], {"train": [a], "val": [b], "test": []})
    with pytest.raises(ValueError, match="two subjects"):
        check_splits([a, Sample("d.bmp", "p1", "s9")], {"train": [a], "val": [], "test": []})
