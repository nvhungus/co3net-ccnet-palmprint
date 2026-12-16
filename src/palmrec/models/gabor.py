"""Learnable Gabor filter layer (LGF) shared by CO3Net and CCNet.

TODO(owner): implement and cite the exact equation of each paper.

Checklist (compare with the official code and note differences in
docs/code_paper_mapping.md):
* which Gabor parameters are learnable and which are fixed in the code,
* whether the kernel mean is subtracted (zero-DC, as in Fusion Code),
* kernel size / number of orientations per stage,
* the softmax-based competition applied to the Gabor responses.
"""

from __future__ import annotations

import torch
from torch import nn


class LearnableGabor(nn.Module):
    def __init__(self, in_channels: int, num_orientations: int, kernel_size: int):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
