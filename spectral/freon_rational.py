"""Freon computed the way the paper does it: a rational (QDWH-style) iteration.

Shumaylov et al., arXiv 2605.11181: Algorithm 4 (coupled Cholesky-factor iteration with
block QR), Sec 2.4.3, App E.4.7 and E.5. 5 iterations (App A/B), float32.

For c = a/b (b made even), each step applies W = (alpha I + beta A)(I + gamma A)^{-1} to
A = L L^T, with L <- W^{b/2} L and C <- W C, so that C -> (G G^T)^{-1/b} and C^a G is the
Freon direction. In the variable y = lambda^{1/b} a step is
    y -> y (alpha + beta y^b) / (1 + gamma y^b)            and the target is y = 1.

What the paper specifies: the form above, minimax (Remez) coefficients, the lower bound
l = (1e-11)^{2/b}, the cushion (1.84e-8)^{1/b}, 5 steps.
What it does not, and is our reading or choice:
  * the coefficients themselves (computed here);
  * the cushion is used as in Polar Express: coefficients are fitted on
    [max(l_t, cushion), u_t] while the true interval [l_t, u_t] is carried forward;
  * Halley's coefficients once the interval is too narrow for a stable Remez fit;
  * the regularisation eps in L L^T = G G^T + eps I.

WARNING: eps is a damping hyperparameter, not a safety detail. On a rank-deficient update
matrix from the tabular benchmark (Adult, dead ReLU units), c = 2/3 returns NaN with the
default 1e-12 (<D, G> comes out negative), is mostly rounding noise at 1e-10, and is
clean from 1e-8 up, where it shrinks the smaller genuine directions. The value is not
yet chosen; see results/tabular_freon.md.
The output is normalised like maps.freon_map (mean-q-norm 1, q = 2 (1 - c)).
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

import numpy as np
import scipy.linalg
import torch

from .maps import _orient, _unorient

STEPS = 5
EPS = 1e-12
LAM_MIN = 1e-22  # the paper's range: smallest sigma^2 / largest sigma^2 the schedule is built for


def _g(y, alpha, beta, gamma, b):
    return y * (alpha + beta * y**b) / (1 + gamma * y**b)


def halley(b: int) -> tuple[float, float, float]:
    """Limit of the minimax fit as the interval shrinks to y = 1."""
    k = (b + 1) / (b - 1)
    return k, 1.0, k


def minimax_coefficients(lo: float, hi: float, b: int) -> tuple[float, float, float]:
    """Remez exchange for min over (alpha, beta, gamma) of max_{[lo,hi]} |1 - g(y)|."""
    sign = np.array([-1.0, 1.0, -1.0, 1.0])
    refs = np.geomspace(lo, hi, 4)
    grid = np.unique(np.concatenate([np.geomspace(lo, hi, 20000), np.linspace(lo, hi, 20000)]))
    best = None
    for _ in range(100):
        # g(y_i) = 1 + sign_i E  is  (A - E B) (alpha, beta, gamma, 1) = 0
        A = np.stack([refs, refs ** (b + 1), -(refs**b), -np.ones(4)], axis=1)
        B = sign[:, None] * np.stack([0 * refs, 0 * refs, refs**b, np.ones(4)], axis=1)
        values, vectors = scipy.linalg.eig(A, B)
        solutions = []
        for E, v in zip(values, vectors.T):
            if np.isfinite(E) and abs(E.imag) < 1e-9 and 0 < E.real < 1 and abs(v[3]) > 0:
                alpha, beta, gamma = (v[:3] / v[3]).real
                if alpha > 0 and beta > 0 and gamma > 0:
                    solutions.append((E.real, alpha, beta, gamma))
        if not solutions:
            break
        E, alpha, beta, gamma = min(solutions)
        error = _g(grid, alpha, beta, gamma, b) - 1
        worst = np.abs(error).max()
        if best is None or worst < best[0]:
            best = (worst, alpha, beta, gamma)
        if worst - E <= 1e-9 * E:
            break
        # new references: the largest error in each run of constant sign
        cuts = np.flatnonzero(np.diff(np.sign(error)) != 0) + 1
        peaks = [seg[np.abs(error[seg]).argmax()] for seg in np.split(np.arange(grid.size), cuts)]
        windows = [peaks[i:i + 4] for i in range(len(peaks) - 3) if error[peaks[i]] < 0]
        if not windows:
            break
        refs = grid[max(windows, key=lambda w: np.abs(error[w]).min())]
    if best is None:
        return halley(b)
    return best[1], best[2], best[3]


@lru_cache(maxsize=None)
def coefficients(b: int, steps: int = STEPS, lam_min: float = LAM_MIN) -> tuple[tuple[float, float, float], ...]:
    lower, upper = lam_min ** (1 / b), 1.0  # lam_min = 1e-22 is the paper's (1e-11)^(2/b)
    cushion = (1.84e-8) ** (1 / b)
    out = []
    for _ in range(steps):
        fit_lo = max(lower, cushion)
        coeffs = halley(b) if (upper - fit_lo) / upper < 0.1 else minimax_coefficients(fit_lo, upper, b)
        y = np.unique(np.concatenate([np.geomspace(lower, upper, 50000), np.linspace(lower, upper, 50000)]))
        image = _g(y, *coeffs, b)
        lower, upper = float(image.min()), float(image.max())
        out.append(coeffs)
    return tuple(out)


def freon_rational_map(G: torch.Tensor, c: float, steps: int = STEPS, eps: float = EPS,
                       lam_min: float = LAM_MIN, chol_gamma: float = 0.0) -> torch.Tensor:
    """D ~ (G G^T)^{-c} G, normalised. Same call shape as maps.freon_map (single matrix or batch).

    Defaults are the paper's algorithm. Two cost cuts, off by default (see freon_fast below):
      lam_min    smallest eigenvalue the schedule must handle. With damping eps every eigenvalue of
                 G G^T + eps I is >= eps, so lam_min = eps is enough and the iteration converges in
                 fewer steps than the paper's range down to 1e-22.
      chol_gamma use a Cholesky inverse instead of the QR when gamma <= chol_gamma. The QR avoids
                 forming I + gamma L L^T, whose rounding error swamps the small directions once gamma
                 is large; for small gamma (the last steps) that is no longer a risk.
    """
    X, transposed = _orient(G)  # float32, rows <= cols
    frac = Fraction(c).limit_denominator(12)
    a, b = frac.numerator, frac.denominator
    if b % 2:
        a, b = 2 * a, 2 * b
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-30)
    if a == 0:
        mean_power = (X**2).sum((-2, -1), keepdim=True) / X.size(-2)
        return _unorient(X / mean_power.sqrt(), transposed)
    k = X.size(-2)
    eye = torch.eye(k, dtype=X.dtype, device=X.device).expand(*X.shape[:-2], k, k)
    # L L^T = X X^T + eps I from a thin QR, without forming X X^T
    L = torch.linalg.qr(torch.cat([X.mT, eps**0.5 * eye], dim=-2), mode="r").R.mT
    L0 = L
    C = eye
    for alpha, beta, gamma in coefficients(b, steps, lam_min):
        if gamma <= chol_gamma:
            V = torch.cholesky_inverse(torch.linalg.cholesky(eye + gamma * (L @ L.mT)))
        else:
            top = gamma**0.5 * L.mT
            block = (top, eye) if gamma <= 1.0 else (L.mT, eye / gamma**0.5)  # scaled to avoid blow-up
            Q = torch.linalg.qr(torch.cat(block, dim=-2), mode="reduced").Q
            Q2 = Q[..., k:, :]
            V = Q2 @ Q2.mT  # (I + gamma L L^T)^{-1}, whichever block was factorised
        rho = beta / gamma
        W = (alpha - rho) * V + rho * eye
        W = 0.5 * (W + W.mT)
        L = torch.linalg.matrix_power(W, b // 2) @ L
        C = W @ C
    D = torch.linalg.matrix_power(C, a) @ X
    if frac == 1:  # q = 0: normalise by the geometric mean of the singular values
        scale = torch.diagonal(L0, dim1=-2, dim2=-1).abs().log().mean(-1).exp()[..., None, None]
        D = D * scale
    else:
        q = 2 * (1 - float(frac))
        mu = ((D * X).sum((-2, -1), keepdim=True) / k) ** (1 / q)
        D = D / mu ** (1 - 2 * float(frac))
    return _unorient(D, transposed)


FAST_EPS = 1e-8
FAST_GAMMA = 8.0


def freon_fast_map(G: torch.Tensor, c: float, eps: float = FAST_EPS, steps: int = 3) -> torch.Tensor:
    """The paper's iteration with its range matched to the damping eps, and Cholesky where safe."""
    return freon_rational_map(G, c, steps=steps, eps=eps, lam_min=eps, chol_gamma=FAST_GAMMA)
