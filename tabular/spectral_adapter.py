"""Swap the spectral map inside the benchmark's own Muon.

Benchmark: Gorishniy et al., "Benchmarking Optimizers for MLPs in Tabular Deep Learning"
(arXiv 2604.15297), https://github.com/yandex-research/tabular-dl-optimizers

Only the map applied to the (Nesterov-momentum) gradient changes. Momentum, the shape
factor, weight decay and the choice of which parameters get the spectral update stay as
in their vendor/muon.py. Run with their project root and this repo's spectral/ on the path.

    use_map("muon")                  their update, untouched
    use_map("kaon")
    use_map("freon:2/3", impl="eigh")        exact, float64
    use_map("freon:2/3", impl="rational")    the paper's 5-step iteration, float32
    use_map("freon:2/3", impl="fast")        same iteration, range matched to eps = 1e-8, Cholesky
                                             in the last steps (spectral/freon_rational.py)
"""
import vendor.muon as theirs

from spectral.freon_rational import freon_fast_map, freon_rational_map
from spectral.maps import freon_map, kaon_map

_THEIR_UPDATE = theirs.muon_update


def use_map(name: str, impl: str = "eigh") -> None:
    if name == "muon":
        theirs.muon_update = _THEIR_UPDATE
        return
    if name == "kaon":
        spectral = kaon_map
    elif name.startswith("freon:"):
        num, _, den = name.split(":", 1)[1].partition("/")
        c = float(num) / float(den or 1)

        def spectral(G):
            if impl == "fast":
                return freon_fast_map(G, c)
            if impl == "rational":
                return freon_rational_map(G, c)
            return freon_map(G, c=c, impl=impl)
    else:
        raise ValueError(f"unknown map {name!r}")

    def update_fn(grad, momentum, beta=0.95, ns_steps=5, nesterov=True):
        momentum.lerp_(grad, 1 - beta)
        update = grad.lerp_(momentum, beta) if nesterov else momentum
        update = spectral(update).to(grad.dtype)
        update *= max(1, grad.size(-2) / grad.size(-1)) ** 0.5
        return update

    theirs.muon_update = update_fn
