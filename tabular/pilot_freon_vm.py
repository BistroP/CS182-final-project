"""Is the paper's rational Freon cheaper than exact Freon here, and does it agree?

Run from the benchmark's project root, in its pinned environment.
  A  matrices  the update matrices the spectral map really receives (Muon-trained snapshots):
               how rank-deficient they are, and where each Freon version puts the update
  B  cost      time per training step: Muon, exact Freon, rational Freon
  C  runs      full training runs with both Freon versions

Writes /content/freon_results.json after every item.
"""
import json
from copy import deepcopy
from pathlib import Path

import torch

import pilot_vm as P
import vendor.muon as theirs
from spectral.freon_rational import freon_rational_map
from spectral.maps import freon_map

OUT = Path("/content/freon_results.json")
C = 2 / 3
NOISE = 1e-6  # singular values below NOISE * largest are at float32 rounding level
SNAPSHOTS = (1, 20, 100, 500)
results = {"matrices": [], "cost": [], "runs": [], "errors": []}


def save():
    OUT.write_text(json.dumps(results, indent=1))


def analyse(M):
    X = M.float()
    if X.size(0) > X.size(1):
        X = X.T
    U, s, _ = torch.linalg.svd(X.double(), full_matrices=False)
    kept = U[:, s > NOISE * s[0]]
    eigh = freon_map(X, C, impl="eigh").double()
    rational = freon_rational_map(X, C).double()

    def outside(D):  # share of the update's energy in directions the matrix does not really have
        return 1 - ((kept.T @ D).norm() ** 2 / D.norm() ** 2).item()

    return {
        "shape": list(X.shape),
        "rank_above_noise": int(kept.size(1)),
        "frac_below_1e-3": (s < 1e-3 * s[0]).double().mean().item(),
        "smallest_over_largest": (s[-1] / s[0]).item(),
        "outside_eigh": outside(eigh),
        "outside_rational": outside(rational),
        "rational_vs_eigh": ((rational - eigh).norm() / eigh.norm()).item(),
    }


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
    for label, spectral, impl, n in (("muon", "muon", "eigh", 100), ("freon exact", "freon:2/3", "eigh", 30),
                                     ("freon rational", "freon:2/3", "rational", 30)):
        ms = P.step_time(dataset_name, config, config["optimizer"], spectral, impl, n)
        results["cost"].append({"dataset": dataset_name, "method": label, "ms_per_step": ms})
        save()
        print("COST", results["cost"][-1], flush=True)


def run(dataset_name, seed, impl):
    config = P.base_config("muon", dataset_name)  # Muon's tuned settings: a check, not a comparison
    P.use_map("freon:2/3", impl=impl)
    with P.tempfile.TemporaryDirectory() as tmp:
        exp = P.lib.experiment.create(f"{tmp}/run", config={"seed": seed, **deepcopy(config)})
        report = P.lib.experiment.run(P.bin.ffn.main, None, exp)
    results["runs"].append({"dataset": dataset_name, "seed": seed, "impl": impl,
                            "test": report["metrics"]["test"]["score"], "time": report["time"],
                            "best_step": report["best_step"]})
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
    for seed in range(3):
        for impl in ("eigh", "rational"):
            attempt(f"run churn {impl} {seed}", run, "churn", seed, impl)
    ms = {(c["dataset"], c["method"]): c["ms_per_step"] for c in results["cost"]}
    if ms.get(("higgs-small", "freon rational"), 1e9) < 120:  # keep the pilot short
        attempt("run higgs rational", run, "higgs-small", 0, "rational")
    print("PILOT DONE", flush=True)
