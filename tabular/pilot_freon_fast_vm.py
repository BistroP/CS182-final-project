"""Check the fast Freon in the benchmark's own pipeline, on the machine the run will use.
Run from the benchmark's project root, in its pinned environment.

  A  matrices  update matrices the spectral map really receives (Muon-trained snapshots), incl. Adult's
               rank-deficient ones that gave NaN before: finite? how far from damped exact Freon?
  B  cost      time per training step: Muon vs fast Freon, at the tuned network sizes
  C  run       one full Higgs run with Muon's tuned settings (a sanity check, not a comparison)

Writes /content/freon_fast_results.json after every item.
"""
import json
from copy import deepcopy
from pathlib import Path

import torch

import pilot_vm as P
import vendor.muon as theirs
from spectral.freon_rational import FAST_EPS, freon_fast_map, freon_rational_map

OUT = Path("/content/freon_fast_results.json")
C = 2 / 3
SNAPSHOTS = (1, 20, 100, 500)
results = {"gpu": torch.cuda.get_device_name(0), "matrices": [], "cost": [], "runs": [], "errors": []}


def save():
    OUT.write_text(json.dumps(results, indent=1))


def damped_exact(M, eps=FAST_EPS):
    X = M.double()
    if X.size(0) > X.size(1):
        X = X.T
    X = X / X.norm()
    U, s, Vh = torch.linalg.svd(X, full_matrices=False)
    D = (U * ((s**2 + eps) ** (-C) * s)) @ Vh
    q = 2 * (1 - C)
    mu = ((D * X).sum() / X.size(0)) ** (1 / q)
    return D / mu ** (1 - 2 * C), s


def analyse(M):
    transposed = M.size(0) > M.size(1)
    ref, s = damped_exact(M)
    out = {"shape": list(M.shape), "rank_above_1e-6": int((s > 1e-6 * s[0]).sum())}
    for name, fn in (("fast", lambda G: freon_fast_map(G, C)), ("paper5_eps1e-8", lambda G: freon_rational_map(G, C, eps=FAST_EPS))):
        D = fn(M.float()).double()
        D = D.T if transposed else D
        out[name + "_finite"] = bool(torch.isfinite(D).all())
        out[name + "_vs_damped_exact"] = ((D - ref).norm() / ref.norm()).item() if out[name + "_finite"] else None
    return out


def matrices(dataset_name):
    config = P.base_config("muon", dataset_name)
    P.use_map("muon")
    torch.manual_seed(0)
    dataset = P.lib.data.build_dataset(**config["data"])
    dataset.try_standardize_labels_()
    dataset = dataset.to_torch(P.DEVICE)
    binary = dataset.task.is_binclass
    y = dataset.data["y"]["train"].to(torch.float if binary else torch.long)
    model = P.bin.ffn.Model(
        n_num_features=dataset.n_num_features, cat_cardinalities=dataset.compute_cat_cardinalities(),
        n_classes=dataset.task.try_compute_n_classes(), num_embeddings_bins=None, **deepcopy(config["model"]),
    ).to(P.DEVICE)
    optimizer = P.bin.ffn.make_optimizer(model, **deepcopy(config["optimizer"]))
    loss_fn = torch.nn.functional.binary_cross_entropy_with_logits if binary else torch.nn.functional.cross_entropy
    seen, original = [], theirs.zeropower_via_newtonschulz5

    def spy(G, steps):
        seen.append(G.detach().float().clone())
        return original(G, steps=steps)

    for step in range(1, max(SNAPSHOTS) + 1):
        theirs.zeropower_via_newtonschulz5 = spy if step in SNAPSHOTS else original
        idx = torch.randint(len(y), (config["batch_size"],), device=P.DEVICE)
        optimizer.zero_grad()
        loss_fn(P.bin.ffn.apply_model_impl(model, dataset, part="train", idx=idx), y[idx]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clipping_norm"])
        optimizer.step()
        if step in SNAPSHOTS:
            for layer, M in enumerate(seen):
                results["matrices"].append({"dataset": dataset_name, "step": step, "layer": layer, **analyse(M)})
                print("MATRIX", results["matrices"][-1], flush=True)
            seen.clear()
            save()
    theirs.zeropower_via_newtonschulz5 = original


def cost(dataset_name):
    config = P.base_config("muon", dataset_name)
    for label, spectral, impl, n in (("muon", "muon", "eigh", 100), ("freon fast", "freon:2/3", "fast", 40)):
        ms = P.step_time(dataset_name, config, config["optimizer"], spectral, impl, n)
        results["cost"].append({"dataset": dataset_name, "method": label, "ms_per_step": ms})
        save()
        print("COST", results["cost"][-1], flush=True)


def run(dataset_name, seed):
    config = P.base_config("muon", dataset_name)
    P.use_map("freon:2/3", impl="fast")
    with P.tempfile.TemporaryDirectory() as tmp:
        exp = P.lib.experiment.create(f"{tmp}/run", config={"seed": seed, **deepcopy(config)})
        report = P.lib.experiment.run(P.bin.ffn.main, None, exp)
    results["runs"].append({"dataset": dataset_name, "seed": seed, "test": report["metrics"]["test"]["score"],
                            "time": report["time"], "best_step": report["best_step"]})
    save()
    print("RUN", results["runs"][-1], flush=True)


def attempt(what, fn, *args):
    try:
        fn(*args)
    except Exception as e:
        P.traceback.print_exc()
        results["errors"].append(f"{what}: {type(e).__name__}: {e}")
        save()
        print("ERROR", results["errors"][-1], flush=True)


if __name__ == "__main__":
    assert not hasattr(torch.optim, "Muon"), "wrong PyTorch: use the pinned environment"
    P.lib.util.init()
    save()
    for d in P.DATASETS:
        attempt(f"cost {d}", cost, d)
    for d in ("adult", "higgs-small", "otto"):
        attempt(f"matrices {d}", matrices, d)
    attempt("run higgs", run, "higgs-small", 0)
    print("PILOT DONE", flush=True)
