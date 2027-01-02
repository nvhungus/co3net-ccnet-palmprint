"""Tests for palmrec.models.gabor (F-02). Synthetic tensors only, no real data."""

import math

import pytest

torch = pytest.importorskip("torch")

from palmrec.models.gabor import LearnableGabor  # noqa: E402

# (kernel_size, num_orientations, init_ratio) of branches CB1, CB2, CB3
BRANCHES = [(35, 9, 1.0), (17, 36, 0.5), (7, 9, 0.25)]


def _layer(ksize=7, n=9, ratio=0.25, in_channels=1, stride=2, **kwargs):
    return LearnableGabor(
        in_channels, n, ksize, stride=stride, padding=ksize // 2, init_ratio=ratio, **kwargs
    )


@pytest.mark.parametrize("ksize, n, ratio", BRANCHES)
@pytest.mark.parametrize("stride, size", [(1, 128), (2, 64), (3, 43)])
def test_output_shape(ksize, n, ratio, stride, size):
    out = _layer(ksize, n, ratio, stride=stride)(torch.randn(2, 1, 128, 128))
    assert out.shape == (2, n, size, size)


@pytest.mark.parametrize("ksize, n, ratio", BRANCHES)
def test_initial_values(ksize, n, ratio):
    layer = _layer(ksize, n, ratio)
    assert layer.sigma.item() == pytest.approx(9.2 * ratio)
    assert layer.f.item() == pytest.approx(0.057 / ratio)
    assert layer.gamma.item() == pytest.approx(2.0)
    assert layer.psi.item() == 0.0
    expected = torch.arange(n) * math.pi / n
    assert torch.allclose(layer.theta.flatten(), expected)


@pytest.mark.parametrize("ksize, n, ratio", BRANCHES)
def test_kernels_have_zero_mean(ksize, n, ratio):
    bank = _layer(ksize, n, ratio).kernel_bank()
    assert bank.shape == (n, 1, ksize, ksize)
    assert bank.mean(dim=(2, 3)).abs().max().item() < 1e-6


def test_zero_mean_can_be_disabled():
    with_dc = _layer(zero_mean=False).kernel_bank()
    assert with_dc.mean(dim=(2, 3)).abs().max().item() > 1e-3
    zero_dc = with_dc - with_dc.mean(dim=(2, 3), keepdim=True)
    assert torch.allclose(zero_dc, _layer().kernel_bank(), atol=1e-6)


def test_kernel_matches_eq_1_at_single_points():
    """Scalar evaluation of Eq. (1), x along the rows as in the official code."""
    ksize, n, ratio = 7, 9, 0.25
    bank = _layer(ksize, n, ratio, zero_mean=False).kernel_bank()
    sigma, f, gamma = 9.2 * ratio, 0.057 / ratio, 2.0
    for k, x, y in [(0, 0, 0), (0, 2, 0), (0, 0, 2), (3, 1, -2), (7, -3, 1)]:
        t = k * math.pi / n
        xr = x * math.cos(t) + y * math.sin(t)
        yr = -x * math.sin(t) + y * math.cos(t)
        envelope = math.exp(-((gamma * xr) ** 2 + yr**2) / (16 * sigma**2))
        expected = -envelope * math.cos(2 * math.pi * f * xr)
        assert bank[k, 0, x + 3, y + 3].item() == pytest.approx(expected, abs=1e-5)


def test_response_ignores_brightness_offset():
    layer = _layer()
    x = torch.randn(1, 1, 32, 32)
    # only positions where the whole kernel lies inside the image
    inner = (..., slice(2, -2), slice(2, -2))
    assert torch.allclose(layer(x)[inner], layer(x + 5.0)[inner], atol=1e-3)


def test_same_kernel_for_every_input_channel():
    """Note (i): a multi-channel layer filters the sum over its input channels."""
    layer = _layer(in_channels=9)
    bank = layer.kernel_bank()
    assert bank.shape == (9, 9, 7, 7)
    assert torch.equal(bank, bank[:, :1].expand_as(bank))
    x = torch.randn(2, 9, 32, 32)
    single = _layer(in_channels=1)
    assert torch.allclose(layer(x), single(x.sum(dim=1, keepdim=True)), atol=1e-4)


def test_default_gradients_reach_only_sigma_gamma_f():
    layer = _layer()
    assert sum(p.numel() for p in layer.parameters() if p.requires_grad) == 3
    layer(torch.randn(2, 1, 32, 32)).pow(2).mean().backward()
    for name in ("sigma", "gamma", "f"):
        grad = getattr(layer, name).grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, name
    assert layer.theta.grad is None
    assert layer.psi.grad is None


@pytest.mark.parametrize("name", ["theta", "psi"])
def test_theta_and_psi_can_be_learned(name):
    layer = _layer(**{f"learn_{name}": True})
    layer(torch.randn(2, 1, 32, 32)).pow(2).mean().backward()
    other = "psi" if name == "theta" else "theta"
    grad = getattr(layer, name).grad
    assert grad is not None and grad.abs().sum() > 0
    assert getattr(layer, other).grad is None


def test_kernels_follow_parameter_updates():
    """The bank is rebuilt at every forward pass, not cached in __init__."""
    layer = _layer()
    x = torch.randn(1, 1, 32, 32)
    before = layer(x)
    with torch.no_grad():
        layer.sigma.mul_(0.5)
    assert not torch.allclose(before, layer(x))
