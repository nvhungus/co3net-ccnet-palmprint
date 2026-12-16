"""PyTorch dataset for palmprint ROI images.

TODO(owner): implement. Before writing it, read the official
``models/dataset.py`` of CO3Net/CCNet and record in
``docs/code_paper_mapping.md``:

* ROI size and normalisation used by the official code,
* the data augmentation actually applied (the papers and the code differ --
  see Seminar 1 report, Sec. 4),
* how the two "real-sample" views per identity are drawn for the
  contrastive loss.
"""

from __future__ import annotations

from torch.utils.data import Dataset

from .splits import Sample


class PalmprintDataset(Dataset):
    def __init__(self, root: str, samples: list[Sample], train: bool = True):
        self.root = root
        self.samples = samples
        self.train = train
        # TODO(owner): map palm_id strings -> contiguous class indices
        # TODO(owner): build transforms
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        raise NotImplementedError
