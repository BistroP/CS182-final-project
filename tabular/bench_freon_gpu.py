"""Time the spectral maps alone on whatever GPU this runs on (no benchmark environment needed).

    tabular/bench_gpu.sh T4        # makes a Colab machine, runs this, always stops the machine

Shapes are the hidden layers the tuned Muon configs use (width 864-992). Prints one JSON line per
(map, width) with ms per call, and the error against float64 damped-exact Freon on a rank-deficient test matrix.
"""
import json
import sys
import time

import torch

sys.path.insert(0, "/content/bench")  # the wrapper unpacks the repo's spectral/ here
from spectral.freon_rational import freon_fast_map, freon_rational_map  # noqa: E402


def newton_schulz(G, steps=5):  # the benchmark's (vendor/muon.py) quintic, bf16
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return X.mT if transposed else X


def timeit(fn, G, n):
    for _ in range(3):
        fn(G)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        fn(G)
    torch.cuda.synchronize()
    return 1000 * (time.time() - t) / n


def damped_exact(G, c, eps):
    X = G.double()
    X = X / X.norm()
    U, s, Vh = torch.linalg.svd(X, full_matrices=False)
    D = (U * ((s**2 + eps) ** (-c) * s)) @ Vh
    q = 2 * (1 - c)
    mu = ((D * X).sum() / X.size(0)) ** (1 / q)
    return D / mu ** (1 - 2 * c)


def test_matrix(k, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(k, k, generator=g, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(k, k, generator=g, dtype=torch.float64))
    s = torch.cat([torch.logspace(0, -3, int(0.6 * k), dtype=torch.float64),
                   1e-9 * torch.ones(k - int(0.6 * k), dtype=torch.float64)])
    return ((U * s) @ V.T).float()


if __name__ == "__main__":
    dev = torch.cuda.get_device_name(0)
    print("DEVICE", dev, "torch", torch.__version__, flush=True)
    C = 2 / 3
    maps = {
        "newton-schulz (Muon)": newton_schulz,
        "paper 5-step QR": lambda G: freon_rational_map(G, C, eps=1e-8),
        "fast (3 steps, Cholesky)": lambda G: freon_fast_map(G, C),
        "fast, QR only": lambda G: freon_rational_map(G, C, steps=3, eps=1e-8, lam_min=1e-8),
        "exact float64 eigh": None,
    }
    from spectral.maps import freon_map
    maps["exact float64 eigh"] = lambda G: freon_map(G, C, impl="eigh")
    for k in (512, 864, 992):
        G = test_matrix(k).cuda()
        ref = damped_exact(G.cpu(), C, 1e-8)
        for name, fn in maps.items():
            ms = timeit(fn, G, 10 if "exact" in name else 20)
            err = None
            if "Muon" not in name and "exact" not in name:
                D = fn(G).double().cpu()
                err = ((D - ref).norm() / ref.norm()).item()
            print("RESULT", json.dumps({"gpu": dev, "k": k, "map": name, "ms": round(ms, 2), "err_vs_damped_exact": err}), flush=True)
    # where the time goes, at k = 992
    G = test_matrix(992).cuda()
    X = G / G.norm()
    pieces = {
        "qr 2k x k reduced": lambda: torch.linalg.qr(torch.cat([X, torch.eye(992, device="cuda")], 0), mode="reduced"),
        "qr 2k x k, R only": lambda: torch.linalg.qr(torch.cat([X, torch.eye(992, device="cuda")], 0), mode="r"),
        "matmul k x k": lambda: X @ X,
        "cholesky": lambda: torch.linalg.cholesky(X @ X.mT + torch.eye(992, device="cuda")),
        "cholesky + inverse": lambda: torch.cholesky_inverse(torch.linalg.cholesky(X @ X.mT + torch.eye(992, device="cuda"))),
    }
    for name, fn in pieces.items():
        ms = timeit(lambda _g: fn(), None, 20)
        print("PIECE", json.dumps({"gpu": dev, "piece": name, "ms": round(ms, 2)}), flush=True)
