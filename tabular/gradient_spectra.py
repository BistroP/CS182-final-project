"""Spectra of the matrices the hidden-layer optimizer transforms while training the tabular MLPs.

    python3 tabular/gradient_spectra.py results/tabular_spectra_full    # writes <out>.npz and <out>.json

Diagnostic, not the benchmark code: our own re-implementation of their MLP, preprocessing and update,
at the tuned configuration of the optimizer doing the training. At each mark we take the
Nesterov-averaged gradient G = U diag(s) V^T of every hidden layer, apply all three maps to that same G,
and record the weight each update puts on each direction, diag(U^T D V).
"""
import json, sys, time
from pathlib import Path

import numpy as np, torch, sklearn.preprocessing

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import spectral.optim as so
from spectral.maps import muon_map, kaon_map
from spectral.freon_rational import freon_fast_map

dev = "mps" if torch.backends.mps.is_available() else "cpu"
MAPS = {"muon": muon_map, "kaon": kaon_map, "freon": lambda X: freon_fast_map(X, 2 / 3)}
real_apply, captured, record = so.apply_map, [], False


def spy(G, method, **kw):
    if record:
        captured.extend(g.detach().float().cpu() for g in G)
    if method == "freon":  # the rational iteration used in the benchmark runs, on the CPU
        return freon_fast_map(G.cpu(), 2 / 3).to(G.device)
    return real_apply(G, method, **kw)


so.apply_map = spy


def load(d):
    p = ROOT / "data/external/tabm" / d
    get = lambda n: np.load(p / n, allow_pickle=True) if (p / n).exists() else None
    num = get("X_num_train.npy").astype(np.float32)
    if d != "otto":
        rng = np.random.default_rng(0)
        q = sklearn.preprocessing.QuantileTransformer(n_quantiles=max(min(len(num) // 30, 1000), 10),
                output_distribution="normal", subsample=10**9, random_state=0)
        q.fit(num + 1e-3 * rng.standard_normal(num.shape) * num.std(0, keepdims=True))
        num = q.transform(num).astype(np.float32)
    xs = [num]
    for n in ("X_bin_train.npy", "X_cat_train.npy"):
        c = get(n)
        if c is None:
            continue
        for j in range(c.shape[1]):
            _, inv = np.unique(c[:, j], return_inverse=True)
            xs.append(np.eye(inv.max() + 1, dtype=np.float32)[inv])
    return torch.tensor(np.concatenate(xs, 1)), torch.tensor(get("Y_train.npy"))


def measure(G):
    U, s, Vh = torch.linalg.svd(G.double(), full_matrices=False)
    arrays = {"s": s.numpy()}
    e = s**2
    info = dict(r=len(s), stable_rank=float(e.sum() / e[0]), top1=float(e[0] / e.sum()),
                below_1e3=float((s / e.sum().sqrt() < 1e-3).double().mean()))
    for name, f in MAPS.items():
        D = f(G).double()
        w = (U.mT @ D @ Vh.mT).diagonal()
        sv2 = torch.linalg.svdvals(D) ** 2
        arrays[name] = w.numpy()
        info[name] = dict(eff=float(sv2.sum() / sv2[0]), top1=float(w[0] ** 2 / (w**2).sum()),
                          off_diagonal=float(1 - (w**2).sum() / (D**2).sum()))
    return info, arrays


def run(d, train, seed, X, y, marks):
    global record
    torch.manual_seed(seed)
    run_name = "freon" if train == "freon" else "main"
    cfg = json.load(open(ROOT / f"results/tabular_runs/{run_name}/state/{d}/{train}/evaluation/seed0.json"))["config"]
    bb, opt = cfg["model"]["backbone"], cfg["optimizer"]
    multi = d == "otto"
    d_in, w = X.shape[1], bb["d_block"]
    layers, k = [], d_in
    for _ in range(bb["n_blocks"]):
        layers += [torch.nn.Linear(k, w), torch.nn.ReLU(), torch.nn.Dropout(bb["dropout"])]; k = w
    head = torch.nn.Linear(w, 9 if multi else 1)
    net = torch.nn.Sequential(*layers, head).to(dev)
    hidden = [m.weight for m in net[:-1] if isinstance(m, torch.nn.Linear)]
    biases = [p for p in net.parameters() if p.ndim == 1]
    mu = so.SpectralOptimizer(hidden, lr=opt["muon"]["lr"], weight_decay=opt["weight_decay"], method=train)
    ad = torch.optim.AdamW([{"params": [head.weight]}, {"params": biases, "weight_decay": 0.0}],
                           lr=opt["lr"], weight_decay=opt["weight_decay"])
    g = torch.Generator().manual_seed(seed); perm = []
    for step in range(1, marks[-1] + 1):
        if len(perm) < cfg["batch_size"]:
            perm = torch.randperm(len(X), generator=g)
        i, perm = perm[: cfg["batch_size"]].to(dev), perm[cfg["batch_size"]:]
        z = net(X[i])
        loss = (torch.nn.functional.cross_entropy(z, y[i]) if multi
                else torch.nn.functional.binary_cross_entropy_with_logits(z[:, 0], y[i]))
        mu.zero_grad(); ad.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        record = step in marks
        captured.clear()
        mu.step(); ad.step()
        if record:
            record = False
            # layer 1 is the only matrix with d_in columns; the others keep their order
            order = sorted(range(len(captured)), key=lambda j: captured[j].shape[1] != d_in)
            yield step, loss.item(), [measure(captured[j]) for j in order]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    datasets = ("higgs-small", "adult", "otto", "churn")
    jobs = [(d, "muon", 0) for d in datasets]
    jobs += [(d, "muon", s) for s in (1, 2) for d in datasets]
    jobs += [("higgs-small", "freon", 0), ("higgs-small", "kaon", 0), ("adult", "kaon", 0), ("otto", "kaon", 0)]
    summary, arrays, cache = [], {}, {}
    for d, train, seed in jobs:
        t0 = time.time()
        if d not in cache:
            X, y = load(d)
            cache[d] = X.to(dev), (y.long() if d == "otto" else y.float()).to(dev)
        marks = (100, 500) if d == "churn" else (100, 1000, 4000)
        for step, loss, layers in run(d, train, seed, *cache[d], marks):
            for layer, (info, arr) in enumerate(layers, 1):
                summary.append(dict(dataset=d, train=train, seed=seed, step=step, layer=layer, loss=loss, **info))
                for name, a in arr.items():
                    arrays[f"{d}|{train}|{seed}|{step}|{layer}|{name}"] = a
            later = layers[1:] or layers
            print(f"{d:11s} {train:5s} seed {seed} step {step:4d} loss {loss:.3f} | later layers: "
                  f"top direction {np.mean([i['top1'] for i, _ in later]):.0%} of gradient; update eff. dirs "
                  + ", ".join(f"{m} {np.mean([i[m]['eff'] for i, _ in later]):.0f}" for m in MAPS), flush=True)
            np.savez_compressed(out.with_suffix(".npz"), **arrays)
            out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
        print(f"  ({time.time() - t0:.0f}s)", flush=True)
    print("DONE", flush=True)
