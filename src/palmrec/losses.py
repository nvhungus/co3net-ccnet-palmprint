"""Training losses shared by CO3Net and CCNet.

total = ce_weight * classification_loss + supcon_weight * SupCon(temperature)

TODO(owner): implement
* the classification head actually used by the official code (it differs
  from plain cross-entropy -- check loss.py / models/ and the Seminar 1
  report, Sec. 4),
* supervised contrastive loss (Khosla et al., NeurIPS 2020) on the two
  real-sample views; record which feature dimension the official code feeds
  into it.
"""

from __future__ import annotations

import torch
from torch import nn


class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
