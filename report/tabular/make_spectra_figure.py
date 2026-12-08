"""Figure: what each optimizer does to the spectrum of one tabular gradient.

    python3 report/tabular/make_spectra_figure.py     # reads results/tabular_spectra_full.npz

Writes report/v2/figures_tabular/fig_tabular_spectra.{pdf,png}. Layer 2, step 1000, seed 0, Muon-trained model.
All three maps are applied to the same gradient; each curve is rescaled to unit norm.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "v2/figures_tabular"
OUT.mkdir(parents=True, exist_ok=True)
data = np.load(HERE.parents[1] / "results/tabular_spectra_full.npz")
PANELS = (("higgs-small", "Higgs-Small"), ("adult", "Adult"), ("otto", "Otto"))
FLOOR = 2e-4

plt.rcParams.update({"font.family": "serif", "font.size": 8, "mathtext.fontset": "cm", "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.15), sharey=True)
for ax, (key, title) in zip(axes, PANELS):
    get = lambda name: data[f"{key}|muon|0|1000|2|{name}"]
    unit = lambda v: np.abs(v) / np.linalg.norm(v)
    s = get("s")
    i = np.arange(1, len(s) + 1)
    ax.plot(i, unit(get("kaon")), ".", ms=2.2, mew=0, color="#eda100", label="Kaon", rasterized=True, zorder=2)
    ax.plot(i, unit(get("muon")), color="#2a78d6", lw=1.4, label="Muon", zorder=3)
    ax.plot(i, unit(get("freon")), color="#e34a1f", lw=1.4, label=r"Freon $c=2/3$", zorder=4)
    ax.plot(i, unit(s), color="#3d3d3a", lw=1.4, ls="--", label="gradient (SGD)", zorder=5)
    ax.set(xscale="log", yscale="log", ylim=(FLOOR, 1.6), xlim=(0.8, len(s) * 1.15), title=title)
    ax.set_xlabel(r"singular direction $i$")
    ax.grid(True, which="major", color="#e4e3df", lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2)
axes[0].set_ylabel("weight on direction $i$\n(unit-norm update)")
handles, labels = axes[0].get_legend_handles_labels()
order = [labels.index(n) for n in ("gradient (SGD)", "Muon", r"Freon $c=2/3$", "Kaon")]
leg = fig.legend([handles[j] for j in order], [labels[j] for j in order], loc="upper center", ncol=4,
                 frameon=False, handlelength=1.8, bbox_to_anchor=(0.54, 1.02))
for h in leg.legend_handles:
    if h.get_label() == "Kaon":
        h.set_markersize(6)
fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.6)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_tabular_spectra.{ext}", dpi=300)
print("wrote", OUT / "fig_tabular_spectra.pdf")
