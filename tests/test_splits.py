import pytest

from palmrec.data import Sample, read_list, split_by_identity, write_list


def _samples(n_subjects=50, hands=2, imgs=4):
    return [
        Sample(f"s{s}_h{h}_{k}.bmp", f"{s}_{h}", str(s))
        for s in range(n_subjects)
        for h in range(hands)
        for k in range(imgs)
    ]


def test_subject_disjoint_and_complete():
    samples = _samples()
    splits = split_by_identity(samples, (0.6, 0.2, 0.2), seed=42)
    subj = {k: {s.subject_id for s in v} for k, v in splits.items()}
    assert not (subj["train"] & subj["val"])
    assert not (subj["train"] & subj["test"])
    assert not (subj["val"] & subj["test"])
    assert sum(len(v) for v in splits.values()) == len(samples)
    assert len(subj["train"]) == 30


def test_deterministic_with_seed():
    a = split_by_identity(_samples(), seed=7)
    b = split_by_identity(_samples(), seed=7)
    c = split_by_identity(_samples(), seed=8)
    assert a == b
    assert a != c


def test_roundtrip(tmp_path):
    samples = _samples(3, 1, 2)
    write_list(samples, tmp_path / "x.txt")
    assert read_list(tmp_path / "x.txt") == samples


def test_two_column_list_uses_palm_as_subject(tmp_path):
    p = tmp_path / "l.txt"
    p.write_text("a.bmp 1\nb.bmp 2\n", encoding="utf-8")
    assert read_list(p)[0] == Sample("a.bmp", "1", "1")


def test_bad_ratios():
    with pytest.raises(ValueError):
        split_by_identity(_samples(), (0.5, 0.5, 0.5))
