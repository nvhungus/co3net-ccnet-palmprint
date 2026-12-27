"""CO3Net (Yang et al., IEEE TIM 2023). Official code: models/compnet.py.

TODO(owner): implement on top of ``gabor.LearnableGabor``:
* coordinate attention block,
* the competition / ordering block (in the official figure it follows only
  the 2nd LGF stage -- verify in the code),
* concatenation of the branches -> FC embedding.
"""

from __future__ import annotations

import torch
from torch import nn


class CO3Net(nn.Module):
    def __init__(self, num_classes: int, **kwargs):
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
