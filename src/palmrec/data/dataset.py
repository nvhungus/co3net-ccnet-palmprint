"""PyTorch dataset for 128 x 128 grayscale palmprint ROIs (F-01, Issue #75).

Behaviour follows rows 1-2 of ``docs/code_paper_mapping.md`` (what the official
``models/dataset.py`` of CO3Net / CCNet does); the code below is our own.

* **Loading.** Each sample is ``root / sample.path``, read as 8-bit grayscale
  and resized to ``image_size x image_size`` (128 in both papers' code).
* **Normalisation.** Per image, over foreground pixels only (``pixel > 0``):
  zero mean and unit (unbiased) std with ``eps = 1e-6``; background pixels
  stay ``0.0``. This is the input contract of ``palmrec.models``.
* **Augmentation** (training only, on by default as in the official code):
  exactly **one** of contrast jitter 0.05, random resized crop (scale 0.8-1,
  square), random perspective 0.15, or a random rotation of +-10 degrees about
  the top-centre or the left-centre point. The two views are augmented
  independently. Switch it off with ``augment=False`` (ablation).
* **Two real views.** In training, view 2 is a *different* image of the same
  palm, drawn at random (the supervised contrastive loss needs real positives).
  The palm -> images index is built once in ``__init__``; the official code
  rescans every label on each call (about 1.4x slower loading, S2-02). A palm
  with a single image falls back to the same image with a second, independent
  augmentation (the official code loops forever in that case); such palms are
  listed in ``single_image_palms``. In evaluation, view 2 is view 1.

``__getitem__`` returns ``((view1, view2), label)`` with two ``float32``
tensors of shape ``(1, image_size, image_size)`` and an ``int`` class index,
so a ``DataLoader`` batch is ``((B,1,H,W), (B,1,H,W)), (B,)``.

Randomness uses the torch RNG only (the choice of augmentation too), so
``DataLoader`` workers are seeded by PyTorch and runs are repeatable with
``palmrec.utils.set_seed``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from .splits import Sample, read_list

EPS = 1e-6


def normalize_foreground(image: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Zero mean / unit std over pixels > 0 of a ``(1, H, W)`` tensor.

    Background (``0``) pixels are left at ``0``. An image with fewer than two
    foreground pixels is returned unchanged (its std is undefined).
    """
    if image.dim() != 3 or image.shape[0] != 1:
        raise ValueError(f"expected a (1, H, W) grayscale tensor, got {tuple(image.shape)}")
    out = image.clone()
    mask = out > 0
    fg = out[mask]
    if fg.numel() < 2:
        return out
    out[mask] = (fg - fg.mean()) / (fg.std() + eps)
    return out


class NormalizeForeground:
    """Transform wrapper around :func:`normalize_foreground` (picklable for workers)."""

    def __init__(self, eps: float = EPS):
        self.eps = eps

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        return normalize_foreground(image, self.eps)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(eps={self.eps})"


class RandomChoice:
    """Apply one transform picked with the torch RNG.

    ``torchvision.transforms.RandomChoice`` picks with Python's ``random``,
    which ``torch.manual_seed`` does not control.
    """

    def __init__(self, transforms: Sequence[Callable]):
        self.transforms = list(transforms)

    def __call__(self, image):
        k = int(torch.randint(len(self.transforms), (1,)))
        return self.transforms[k](image)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.transforms})"


def build_transform(image_size: int = 128, augment: bool = True) -> Callable:
    """PIL grayscale image -> normalised ``(1, image_size, image_size)`` tensor."""
    steps: list[Callable] = [T.Resize((image_size, image_size))]
    if augment:
        rotate = [
            T.RandomRotation(degrees=10, interpolation=InterpolationMode.BICUBIC, center=center)
            for center in ((0.5 * image_size, 0.0), (0.0, 0.5 * image_size))
        ]
        steps.append(
            RandomChoice(
                [
                    T.ColorJitter(contrast=0.05),
                    T.RandomResizedCrop(image_size, scale=(0.8, 1.0), ratio=(1.0, 1.0)),
                    T.RandomPerspective(distortion_scale=0.15, p=1.0),
                    RandomChoice(rotate),
                ]
            )
        )
    steps += [T.ToTensor(), NormalizeForeground()]
    return T.Compose(steps)


class PalmprintDataset(Dataset):
    """ROI dataset over a split list (see ``splits/README.md``).

    Args:
        root: folder the sample paths are relative to (e.g. ``data/tongji``).
        samples: the split, as returned by :func:`palmrec.data.read_list`.
        train: draw a second real image of the same palm and augment.
        image_size: output side length.
        augment: apply the training augmentation; defaults to ``train``.
        class_to_idx: palm id -> class index. By default the sorted palm ids of
            ``samples`` are numbered ``0 .. K-1``. Pass the training mapping to
            label a closed-set gallery / probe split with the same indices.
        transform: replaces the default transform (PIL image -> tensor).
    """

    def __init__(
        self,
        root: str | Path,
        samples: Sequence[Sample],
        train: bool = True,
        *,
        image_size: int = 128,
        augment: bool | None = None,
        class_to_idx: Mapping[str, int] | None = None,
        transform: Callable | None = None,
    ):
        if not samples:
            raise ValueError("empty sample list")
        self.root = Path(root)
        self.samples = list(samples)
        self.train = train
        self.image_size = image_size
        self.augment = train if augment is None else augment

        if class_to_idx is None:
            palms = sorted({s.palm_id for s in self.samples})
            class_to_idx = {palm: i for i, palm in enumerate(palms)}
        else:
            unknown = sorted({s.palm_id for s in self.samples} - set(class_to_idx))
            if unknown:
                raise KeyError(f"palm ids missing from class_to_idx: {unknown[:5]}")
        self.class_to_idx = dict(class_to_idx)
        self.num_classes = len(self.class_to_idx)
        self.labels = [self.class_to_idx[s.palm_id] for s in self.samples]

        # palm -> indices of its images, built once; _position[i] = place of i in its group
        groups: dict[int, list[int]] = {}
        self._position: list[int] = []
        for i, label in enumerate(self.labels):
            group = groups.setdefault(label, [])
            self._position.append(len(group))
            group.append(i)
        self._groups = groups
        self.single_image_palms = sorted(
            self.samples[g[0]].palm_id for g in groups.values() if len(g) == 1
        )

        self.transform = transform or build_transform(image_size, self.augment)

    @classmethod
    def from_list(cls, root: str | Path, list_path: str | Path, **kwargs) -> PalmprintDataset:
        """Build the dataset from a split file such as ``splits/tongji/train.txt``."""
        return cls(root, read_list(list_path), **kwargs)

    def __len__(self) -> int:
        return len(self.samples)

    def _load(self, index: int) -> Image.Image:
        with Image.open(self.root / self.samples[index].path) as image:
            return image.convert("L")

    def other_index(self, index: int) -> int:
        """A random index of another image of the same palm (``index`` if it is alone)."""
        group = self._groups[self.labels[index]]
        if len(group) == 1:
            return index
        r = int(torch.randint(len(group) - 1, (1,)))
        if r >= self._position[index]:
            r += 1
        return group[r]

    def __getitem__(self, index: int):
        image = self._load(index)
        view1 = self.transform(image)
        if not self.train:
            return (view1, view1), self.labels[index]
        other = self.other_index(index)
        view2 = self.transform(image if other == index else self._load(other))
        return (view1, view2), self.labels[index]
