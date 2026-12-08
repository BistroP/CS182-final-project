"""Short pilot on a Colab GPU. Run from the benchmark's project root.

  A  reproduction  rerun their published best configs and compare, seed by seed
  B  smoke         one Freon 2/3 and one Kaon run through their pipeline
  C  cost          time per training step of every method at their network sizes

Writes /content/pilot_results.json after every item, so a partial run is still useful.
"""
import json
import sys
import tempfile
import time
import tomllib
import traceback
from copy import deepcopy
from pathlib import Path

# Needs the benchmark's pinned environment (uv.lock). Newer PyTorch has its own
# torch.optim.Muon, which their get_optimizer_class would silently prefer over theirs.
sys.path.insert(0, str(Path.cwd()))

import torch  # noqa: E402

import bin.ffn  # noqa: E402
import lib.data  # noqa: E402
import lib.experiment  # noqa: E402
import lib.util  # noqa: E402
from spectral_adapter import use_map  # noqa: E402

OUT = Path("/content/pilot_results.json")
EXP = Path("exp/mlp")
DATASETS = ("churn", "adult", "higgs-small", "otto")
DEVICE = torch.device("cuda:0")
results = {"env": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)},
           "reproduction": [], "smoke": [], "cost": [], "errors": []}


def save():
    OUT.write_text(json.dumps(results, indent=1))


def base_config(optim, dataset):
    return tomllib.loads((EXP / optim / dataset / "evaluation" / "config.toml").read_text())["base_config"]


def run_one(config, seed, spectral="muon"):
    use_map(spectral)
    with tempfile.TemporaryDirectory() as tmp:
        exp = lib.experiment.create(f"{tmp}/run", config={"seed": seed, **deepcopy(config)})
        return lib.experiment.run(bin.ffn.main, None, exp)


def reproduce(optim, dataset, seeds):
    theirs = json.loads((EXP / optim / dataset / "evaluation" / "report.json").read_text())["experiments"]
    theirs = {e["config"]["seed"]: e["report"] for e in theirs}
    for seed in seeds:
        start = time.time()
        report = run_one(base_config(optim, dataset), seed)
        results["reproduction"].append({
            "optim": optim, "dataset": dataset, "seed": seed,
            "ours": report["metrics"]["test"]["score"], "theirs": theirs[seed]["metrics"]["test"]["score"],
            "our_time": report["time"], "their_time": theirs[seed]["time"], "wall": time.time() - start,
            "our_best_step": report["best_step"], "their_best_step": theirs[seed]["best_step"],
        })
        save()
        print("REPRO", results["reproduction"][-1], flush=True)


def step_time(dataset_name, config, optimizer_config, spectral, impl, n_steps):
    use_map(spectral, impl=impl)
    torch.manual_seed(0)
    dataset = lib.data.build_dataset(**config["data"])
    dataset.try_standardize_labels_()
    dataset = dataset.to_torch(DEVICE)
    binary = dataset.task.is_binclass
    y = dataset.data["y"]["train"].to(torch.float if binary else torch.long)
    model = bin.ffn.Model(
        n_num_features=dataset.n_num_features, cat_cardinalities=dataset.compute_cat_cardinalities(),
        n_classes=dataset.task.try_compute_n_classes(), num_embeddings_bins=None, **deepcopy(config["model"]),
    ).to(DEVICE)
    optimizer = bin.ffn.make_optimizer(model, **deepcopy(optimizer_config))
    loss_fn = torch.nn.functional.binary_cross_entropy_with_logits if binary else torch.nn.functional.cross_entropy

    def step():
        idx = torch.randint(len(y), (config["batch_size"],), device=DEVICE)
        optimizer.zero_grad()
        loss_fn(bin.ffn.apply_model_impl(model, dataset, part="train", idx=idx), y[idx]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clipping_norm"])
        optimizer.step()

    for _ in range(5):
        step()
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(n_steps):
        step()
    torch.cuda.synchronize()
    return 1000 * (time.time() - start) / n_steps


def cost(dataset):
    config = base_config("muon", dataset)  # one network size per dataset for all methods
    muon = config["optimizer"]
    adamw = {"type": "AdamW", "lr": 1e-3, "weight_decay": 0.01}
    sgd = {"type": "SGD", "lr": 0.01, "momentum": 0.9, "dampening": 0.9, "weight_decay": 0.01}
    for label, opt, spectral, impl, n in (
        ("sgd", sgd, "muon", "eigh", 100), ("adamw", adamw, "muon", "eigh", 100),
        ("muon", muon, "muon", "eigh", 100), ("kaon", muon, "kaon", "eigh", 100),
        ("freon eigh", muon, "freon:2/3", "eigh", 30), ("freon svd", muon, "freon:2/3", "svd", 10),
    ):
        ms = step_time(dataset, config, opt, spectral, impl, n)
        results["cost"].append({"dataset": dataset, "method": label, "ms_per_step": ms,
                                "blocks": config["model"]["backbone"]["n_blocks"],
                                "width": config["model"]["backbone"]["d_block"]})
        save()
        print("COST", results["cost"][-1], flush=True)


def attempt(what, fn, *args):
    try:
        fn(*args)
    except Exception as e:  # keep going; the pilot should report what failed
        traceback.print_exc()
        results["errors"].append(f"{what}: {type(e).__name__}: {e}")
        save()
        print("ERROR", results["errors"][-1], flush=True)


def smoke():
    config = base_config("muon", "churn")  # Muon's tuned settings, so not a fair comparison
    for spectral in ("freon:2/3", "kaon"):
        report = run_one(config, 0, spectral)
        results["smoke"].append({"method": spectral, "test": report["metrics"]["test"]["score"],
                                 "time": report["time"], "best_step": report["best_step"]})
        save()
        print("SMOKE", results["smoke"][-1], flush=True)


if __name__ == "__main__":
    assert not hasattr(torch.optim, "Muon"), "wrong PyTorch: use the pinned environment"
    lib.util.init()
    save()
    for optim in ("muon", "adamw", "sgd"):
        attempt(f"repro churn {optim}", reproduce, optim, "churn", range(5))
    attempt("smoke", smoke)
    for dataset in DATASETS:
        attempt(f"cost {dataset}", cost, dataset)
    for dataset in ("adult", "higgs-small"):  # larger networks, one seed each
        attempt(f"repro {dataset} muon", reproduce, "muon", dataset, range(1))
    print("PILOT DONE", flush=True)
