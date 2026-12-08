import math

import numpy as np
import pytest
import torch

from spectral.freon_rational import _g, coefficients, freon_fast_map, freon_rational_map, minimax_coefficients


def exact(G, c):
    U, s, Vh = torch.linalg.svd(G.double(), full_matrices=False)
    q = 2 * (1 - c)
    mu = torch.exp(torch.log(s).mean()) if q == 0 else (s**q).mean() ** (1 / q)
    return (U * (s / mu) ** (1 - 2 * c)) @ Vh


@pytest.mark.parametrize("low", [0.5, 0.1, 0.01])
def test_coefficients_reduce_to_qdwh_for_the_polar_case(low):
    d = (4 * (1 - low**2) / low**4) ** (1 / 3)
    a = math.sqrt(1 + d) + 0.5 * math.sqrt(8 - 4 * d + 8 * (2 - low**2) / (low**2 * math.sqrt(1 + d)))
    alpha, beta, gamma = minimax_coefficients(low, 1.0, 2)
    y = np.linspace(low, 1, 20001)
    scale = 1 + np.abs(_g(y, alpha, beta, gamma, 2) - 1).max()  # QDWH scales so that max g = 1
    expected = (a, (a - 1) ** 2 / 4, a + (a - 1) ** 2 / 4 - 1)
    np.testing.assert_allclose((alpha / scale, beta / scale, gamma), expected, rtol=1e-4)


@pytest.mark.parametrize("b", [2, 4, 6])
def test_five_steps_converge_down_to_the_stated_bound(b):
    sigma = np.logspace(-8, 0, 200)
    y = sigma ** (2 / b)
    for coeffs in coefficients(b):
        y = _g(y, *coeffs, b)
    assert np.abs(y - 1).max() < 0.01


@pytest.mark.parametrize("c", [1 / 4, 1 / 3, 1 / 2, 2 / 3, 3 / 4, 1.0])
def test_matches_exact_freon_on_a_well_conditioned_matrix(c):
    G = torch.randn(96, 160, generator=torch.Generator().manual_seed(0))
    D = freon_rational_map(G, c).double()
    assert (D - exact(G, c)).norm() / exact(G, c).norm() < 0.03


def test_tall_and_batched_inputs():
    G = torch.randn(3, 40, 24, generator=torch.Generator().manual_seed(1))
    D = freon_rational_map(G, 2 / 3)
    assert D.shape == G.shape and D.dtype == torch.float32
    torch.testing.assert_close(D[1], freon_rational_map(G[1], 2 / 3), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(freon_rational_map(G[0].T, 2 / 3), D[0].T, rtol=1e-4, atol=1e-5)


def test_c_zero_is_the_normalised_gradient():
    G = torch.randn(20, 30, generator=torch.Generator().manual_seed(2))
    torch.testing.assert_close(freon_rational_map(G, 0.0).double(), exact(G, 0.0), rtol=1e-5, atol=1e-6)


def damped_exact(G, c, eps):
    X = G.double() / G.double().norm()
    U, s, Vh = torch.linalg.svd(X, full_matrices=False)
    D = (U * ((s**2 + eps) ** (-c) * s)) @ Vh
    q = 2 * (1 - c)
    return D / (((D * X).sum() / X.size(0)) ** (1 / q)) ** (1 - 2 * c)


def rank_deficient(k=96, dead=24, seed=3):
    """Spectrum over four decades, plus dead rows and columns like Adult's dead ReLU units."""
    g = torch.Generator().manual_seed(seed)
    G = torch.randn(k, k, generator=g) * torch.logspace(0, -4, k)
    G[:dead] = 0
    G[:, :dead // 2] = 0
    return G


def test_the_default_schedule_is_still_the_papers():
    assert coefficients(6) == coefficients(6, 5, 1e-22)
    assert abs(coefficients(6)[0][0] - 11.3539) < 1e-3 and abs(coefficients(6)[0][1] - 29562.97) < 1


def test_fast_freon_is_close_to_damped_exact_on_a_rank_deficient_matrix():
    G = rank_deficient()
    D = freon_fast_map(G, 2 / 3).double()
    assert torch.isfinite(D).all()
    ref = damped_exact(G, 2 / 3, 1e-8)
    assert (D - ref).norm() / ref.norm() < 0.03
    paper = freon_rational_map(G, 2 / 3, eps=1e-8).double()
    assert (D - ref).norm() <= 1.2 * (paper - ref).norm()  # no worse than the paper's five steps


def test_cholesky_steps_agree_with_qr_steps():
    G = rank_deficient()
    qr = freon_rational_map(G, 2 / 3, steps=3, eps=1e-8, lam_min=1e-8)
    chol = freon_fast_map(G, 2 / 3)
    assert (qr - chol).norm() / qr.norm() < 1e-3
