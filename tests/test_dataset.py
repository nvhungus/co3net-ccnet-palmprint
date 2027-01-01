"""Tests for palmrec.data.dataset (F-01). Fake images only, no real data."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from PIL import Image  # noqa: E402

from palmrec.data import Sample, write_list  # noqa: E402
from palmrec.data.dataset import (  # noqa: E402
    PalmprintDataset,
    build_transform,
    normalize_foreground,
)

SIZE = 128


def _fake_folder(tmp_path, palms=("p2", "p0", "p1"), per_palm=3, single=("solo",), size=SIZE):
    """ROI-like images: zero border, random foreground 1..255; returns the samples."""
    rng = np.random.default_rng(0)
    samples = []
    for palm in list(palms) + list(single):
        n = 1 if palm in single else per_palm
        for k in range(n):
            a = np.zeros((size, size), dtype=np.uint8)
            a[8:-8, 8:-8] = rng.integers(1, 256, size=(size - 16, size - 16))
            rel = f"{palm}/{k}.png"
            (tmp_path / palm).mkdir(exist_ok=True)
            Image.fromarray(a).save(tmp_path / rel)
            samples.append(Sample(rel, palm, palm))
    return samples


def _plain(tmp_path, rel):
    """Reference tensor of one image without augmentation."""
    with Image.open(tmp_path / rel) as im:
        return build_transform(SIZE, augment=False)(im.convert("L"))


# --- normalisation -------------------------------------------------------------------------


def test_normalize_foreground_contract():
    x = torch.zeros(1, 10, 10)
    x[0, 2:8, 2:8] = torch.rand(6, 6) + 0.1
    y = normalize_foreground(x)
    mask = x > 0
    assert torch.all(y[~mask] == 0)
    assert y[mask].mean().abs() < 1e-5
    assert (y[mask].std() - 1).abs() < 1e-4
    expected = (x[mask] - x[mask].mean()) / (x[mask].std() + 1e-6)
    assert torch.allclose(y[mask], expected)
    assert torch.all(x[mask] > 0)  # input not modified in place


def test_normalize_foreground_edge_cases():
    assert torch.equal(normalize_foreground(torch.zeros(1, 4, 4)), torch.zeros(1, 4, 4))
    with pytest.raises(ValueError):
        normalize_foreground(torch.rand(3, 4, 4))


def test_plain_transform_matches_formula(tmp_path):
    samples = _fake_folder(tmp_path)
    with Image.open(tmp_path / samples[0].path) as im:
        a = torch.from_numpy(np.array(im.convert("L"), dtype=np.float32) / 255.0)[None]
    y = _plain(tmp_path, samples[0].path)
    assert y.shape == (1, SIZE, SIZE) and y.dtype == torch.float32
    assert torch.allclose(y, normalize_foreground(a), atol=1e-6)


def test_resize_to_image_size(tmp_path):
    Image.fromarray(np.full((100, 90), 50, dtype=np.uint8)).save(tmp_path / "small.png")
    ds = PalmprintDataset(tmp_path, [Sample("small.png", "a", "a")], train=False)
    (v1, _), _ = ds[0]
    assert v1.shape == (1, SIZE, SIZE)


# --- labels --------------------------------------------------------------------------------


def test_class_indices_sorted_and_contiguous(tmp_path):
    samples = _fake_folder(tmp_path)
    ds = PalmprintDataset(tmp_path, samples)
    assert ds.class_to_idx == {"p0": 0, "p1": 1, "p2": 2, "solo": 3}
    assert ds.num_classes == 4
    assert ds.labels == [ds.class_to_idx[s.palm_id] for s in samples]


def test_shared_class_mapping(tmp_path):
    samples = _fake_folder(tmp_path)
    mapping = {"p0": 5, "p1": 6, "p2": 7, "solo": 8, "unused": 9}
    ds = PalmprintDataset(tmp_path, samples, train=False, class_to_idx=mapping)
    assert ds.num_classes == 5
    assert ds[0][1] == 7
    with pytest.raises(KeyError):
        PalmprintDataset(tmp_path, samples, class_to_idx={"p0": 0})


def test_empty_samples_rejected(tmp_path):
    with pytest.raises(ValueError):
        PalmprintDataset(tmp_path, [])


# --- two real views ------------------------------------------------------------------------


def test_second_view_is_another_image_of_the_same_palm(tmp_path):
    samples = _fake_folder(tmp_path)
    ds = PalmprintDataset(tmp_path, samples)
    torch.manual_seed(0)
    for i in range(len(ds)):
        if samples[i].palm_id == "solo":
            continue
        drawn = {ds.other_index(i) for _ in range(60)}
        same_palm = {j for j, s in enumerate(samples) if s.palm_id == samples[i].palm_id}
        assert drawn == same_palm - {i}  # never itself, every other image reachable


def test_train_views_come_from_two_different_images(tmp_path):
    samples = _fake_folder(tmp_path)
    ds = PalmprintDataset(tmp_path, samples, augment=False)
    plain = [_plain(tmp_path, s.path) for s in samples]
    torch.manual_seed(1)
    (v1, v2), label = ds[0]
    assert isinstance(label, int) and label == ds.class_to_idx["p2"]
    assert torch.equal(v1, plain[0])
    matches = [j for j, p in enumerate(plain) if torch.equal(v2, p)]
    assert len(matches) == 1 and matches[0] != 0
    assert samples[matches[0]].palm_id == samples[0].palm_id


def test_single_image_palm_falls_back_to_itself(tmp_path):
    samples = _fake_folder(tmp_path)
    ds = PalmprintDataset(tmp_path, samples)
    solo = next(i for i, s in enumerate(samples) if s.palm_id == "solo")
    assert ds.single_image_palms == ["solo"]
    assert ds.other_index(solo) == solo
    (v1, v2), _ = ds[solo]
    assert v1.shape == v2.shape == (1, SIZE, SIZE)


def test_eval_mode_is_deterministic_and_unaugmented(tmp_path):
    samples = _fake_folder(tmp_path)
    ds = PalmprintDataset(tmp_path, samples, train=False)
    assert ds.augment is False
    (v1, v2), _ = ds[2]
    assert v2 is v1
    assert torch.equal(v1, _plain(tmp_path, samples[2].path))


# --- augmentation --------------------------------------------------------------------------


def test_augmentation_is_seeded_and_changes_the_image(tmp_path):
    samples = _fake_folder(tmp_path)
    ds = PalmprintDataset(tmp_path, samples)
    assert ds.augment is True
    torch.manual_seed(3)
    a = [ds[0][0][0] for _ in range(8)]
    torch.manual_seed(3)
    b = [ds[0][0][0] for _ in range(8)]
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    plain = _plain(tmp_path, samples[0].path)
    assert any(not torch.allclose(x, plain) for x in a)
    assert all(x.shape == (1, SIZE, SIZE) and torch.isfinite(x).all() for x in a)


def test_augmentation_can_be_switched_off(tmp_path):
    samples = _fake_folder(tmp_path)
    ds = PalmprintDataset(tmp_path, samples, augment=False)
    plain = _plain(tmp_path, samples[0].path)
    assert all(torch.equal(ds[0][0][0], plain) for _ in range(5))


# --- loading helpers -----------------------------------------------------------------------


def test_from_list_and_dataloader_batch(tmp_path):
    samples = _fake_folder(tmp_path)
    write_list(samples, tmp_path / "train.txt")
    ds = PalmprintDataset.from_list(tmp_path, tmp_path / "train.txt")
    assert len(ds) == len(samples)
    loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False)
    (x1, x2), y = next(iter(loader))
    assert x1.shape == x2.shape == (4, 1, SIZE, SIZE)
    assert y.shape == (4,) and y.dtype == torch.int64
