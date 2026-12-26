"""CCNet (Yang et al., IEEE TIFS 2023). Official code: models/ccnet.py.

TODO(owner): implement on top of ``gabor.LearnableGabor``:
* comprehensive competition block: channel, x- and y-direction softmax
  competition combined with ``com_weight`` (0.8 for the channel term),
* squeeze-and-excitation,
* 1st- and 2nd-order texture branches -> concatenation -> FC embedding.
"""

from __future__ import annotations

import torch
from torch import nn


class CCNet(nn.Module):
    def __init__(self, num_classes: int, com_weight: float = 0.8, **kwargs):
        super().__init__()
        raise NotImplementedError

    def forward(
        self, x: torch.Tensor, labels: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(logits, supcon_features)`` (see ``palmrec.models`` contract)."""
        raise NotImplementedError

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return the L2-normalized 2048-d embedding used for matching."""
        raise NotImplementedError
