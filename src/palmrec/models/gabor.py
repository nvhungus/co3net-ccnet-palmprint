"""Learnable Gabor filter layer (LGF) shared by CO3Net and CCNet.

Implements Eq. (1) of CO3Net (Yang et al., IEEE TIM 2023, p. 4) and Eq. (1) of
CCNet (Yang et al., IEEE TIFS 2023, p. 5162). The layer comes from CompNet
(Liang et al., IEEE Signal Processing Letters, 2021). Where the papers and the
official code differ we follow the code; see row 3 and notes (b), (c), (h), (i)
of docs/code_paper_mapping.md. The competition between orientations is not part
of this layer, it belongs to ``co3net.py`` and ``ccnet.py``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

# Initial values of the official code for init_ratio = 1 (35 x 35 kernels).
SIGMA_INIT = 9.2
FREQ_INIT = 0.057
GAMMA_INIT = 2.0


class LearnableGabor(nn.Module):
    """Bank of real Gabor filters with learnable shape, Eq. (1) of both papers.

    For orientation ``theta_k = k * pi / N``::

        x_t =  x cos(theta_k) + y sin(theta_k)
        y_t = -x sin(theta_k) + y cos(theta_k)
        G_k = -exp(-((gamma x_t)^2 + y_t^2) / (16 sigma^2)) * cos(2 pi f x_t + psi)

    ``sigma``, ``gamma`` and ``f`` are one learnable scalar each, shared by all
    orientations. ``theta`` and ``psi`` are fixed by default, as in the official
    code (note (b)).

    Args:
        in_channels: input channels; all of them share the same kernel (note (i)).
        num_orientations: number of filters N, i.e. output channels.
        kernel_size: odd side length of the kernels.
        stride, padding: parameters of the 2-D convolution.
        init_ratio: scale of the initial filter (1, 0.5, 0.25 for kernels 35, 17, 7).
        zero_mean: subtract the mean of every kernel, so that the response does
            not depend on the local brightness (note (c)).
        learn_theta, learn_psi: also learn the orientations / the phase.
    """

    def __init__(
        self,
        in_channels: int,
        num_orientations: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        init_ratio: float = 1.0,
        zero_mean: bool = True,
        learn_theta: bool = False,
        learn_psi: bool = False,
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        if init_ratio <= 0:
            raise ValueError(f"init_ratio must be positive, got {init_ratio}")
        self.in_channels = in_channels
        self.num_orientations = num_orientations
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.zero_mean = zero_mean

        self.sigma = nn.Parameter(torch.tensor([SIGMA_INIT * init_ratio]))
        self.gamma = nn.Parameter(torch.tensor([GAMMA_INIT]))
        self.f = nn.Parameter(torch.tensor([FREQ_INIT / init_ratio]))
        theta = torch.arange(num_orientations, dtype=torch.float32) * math.pi / num_orientations
        self.theta = nn.Parameter(theta, requires_grad=learn_theta)
        self.psi = nn.Parameter(torch.zeros(1), requires_grad=learn_psi)

    def kernel_bank(self) -> torch.Tensor:
        """Kernels for the current parameters, shape ``(N, in_channels, k, k)``."""
        half = self.kernel_size // 2
        coords = torch.arange(-half, half + 1, device=self.sigma.device, dtype=self.sigma.dtype)
        # x runs along the rows and y along the columns, as in the official code
        x, y = torch.meshgrid(coords, coords, indexing="ij")

        theta = self.theta.view(-1, 1, 1)
        x_t = x * torch.cos(theta) + y * torch.sin(theta)
        y_t = -x * torch.sin(theta) + y * torch.cos(theta)

        envelope = torch.exp(-((self.gamma * x_t) ** 2 + y_t**2) / (16 * self.sigma**2))
        bank = -envelope * torch.cos(2 * math.pi * self.f * x_t + self.psi)
        if self.zero_mean:
            bank = bank - bank.mean(dim=(1, 2), keepdim=True)
        return bank.unsqueeze(1).expand(-1, self.in_channels, -1, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Filter ``(B, in_channels, H, W)`` into ``(B, N, H', W')``."""
        # rebuilt at every call because sigma, gamma and f change during training
        return F.conv2d(x, self.kernel_bank(), stride=self.stride, padding=self.padding)
