import numpy as np
import pytest

from palmrec import metrics


def test_perfect_separation_similarity():
    g = [0.9, 0.8, 0.95]
    i = [0.1, 0.2, 0.3, 0.4]
    e, t = metrics.eer(g, i)
    assert e == pytest.approx(0.0)
    assert 0.4 < t <= 0.8


def test_perfect_separation_distance():
    g = [0.05, 0.1, 0.12]
    i = [0.4, 0.45, 0.5]
    e, t = metrics.eer(g, i, is_distance=True)
    assert e == pytest.approx(0.0)
    assert 0.12 <= t < 0.4


def test_identical_distributions_eer_half():
    rng = np.random.default_rng(0)
    s = rng.normal(size=20000)
    e, _ = metrics.eer(s, rng.permutation(s))
    assert e == pytest.approx(0.5, abs=0.01)


def test_gaussian_eer_matches_theory():
    # genuine ~ N(2, 1), impostor ~ N(0, 1): EER = Phi(-1) ~ 0.1587
    rng = np.random.default_rng(1)
    g = rng.normal(2, 1, 200_000)
    i = rng.normal(0, 1, 200_000)
    e, t = metrics.eer(g, i)
    assert e == pytest.approx(0.1587, abs=0.005)
    assert t == pytest.approx(1.0, abs=0.05)


def test_threshold_at_far_and_rates():
    i = np.arange(1000) / 1000.0           # similarities
    t = metrics.threshold_at_far(i, 0.01)
    r = metrics.rates_at_threshold([1.0], i, t)
    assert r["far"] <= 0.01
    assert r["far"] == pytest.approx(0.01)


def test_distance_and_similarity_agree():
    rng = np.random.default_rng(2)
    g = rng.uniform(0.0, 0.4, 500)
    i = rng.uniform(0.3, 1.0, 5000)
    e_d, t_d = metrics.eer(g, i, is_distance=True)
    e_s, t_s = metrics.eer(-g, -i)
    assert e_d == pytest.approx(e_s)
    assert t_d == pytest.approx(-t_s)
    tar_d, _ = metrics.tar_at_far(g, i, 1e-3, is_distance=True)
    tar_s, _ = metrics.tar_at_far(-g, -i, 1e-3)
    assert tar_d == pytest.approx(tar_s)


def test_summary_keys():
    out = metrics.summary([0.9, 0.8], [0.1, 0.2], far_targets=(1e-2,))
    assert {"eer", "eer_threshold", "d_prime", "tar@far=0.01"} <= out.keys()


def test_empty_scores_rejected():
    with pytest.raises(ValueError):
        metrics.eer([], [0.1])
