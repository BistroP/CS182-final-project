#!/usr/bin/env python3
"""Plot mean ± standard deviation across seeds, from train_flickr8k.py CSV outputs."""
import argparse
import csv
from pathlib import Path
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--out', default='figures/optimizer_convergence')
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 456])
    a = ap.parse_args()
    results = Path(a.results)
    metrics = [('i2t_r1', 'Image to text R@1 (%)'), ('t2i_r1', 'Text to image R@1 (%)'), ('val_loss', 'Validation contrastive loss')]
    colors = {'muon': '#377eb8', 'kaon': '#e68a2e', 'freon': '#4daf4a'}
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), constrained_layout=True)
    for name in ('muon', 'kaon', 'freon'):
        runs = []
        for seed in a.seeds:
            file = results / f'{name}_seed{seed}' / 'metrics.csv'
            if not file.is_file():
                raise SystemExit(f'Missing required run: {file}')
            with file.open(newline='') as f:
                rows = list(csv.DictReader(f))
            if not rows:
                raise SystemExit(f'Empty metrics: {file}')
            runs.append(rows)
        epochs = np.array([int(r['epoch']) for r in runs[0]])
        if not np.array_equal(epochs, np.arange(1, len(epochs)+1)):
            raise SystemExit(f'Nonsequential epoch numbering: {name}')
        for run in runs[1:]:
            if [int(r['epoch']) for r in run] != list(epochs):
                raise SystemExit(f'Mismatched epoch counts for {name}')
        for ax, (key, ylabel) in zip(axes, metrics):
            values = np.array([[float(r[key]) for r in run] for run in runs], dtype=float)
            if not np.isfinite(values).all():
                raise SystemExit(f'Nonfinite metric {key}: {name}')
            if key.endswith('_r1'):
                values *= 100
            mean = values.mean(axis=0)
            std = values.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros_like(mean)
            ax.plot(epochs, mean, label=name.capitalize(), color=colors[name], linewidth=2)
            ax.fill_between(epochs, mean-std, mean+std, color=colors[name], alpha=.17, linewidth=0)
            ax.set(xlabel='Epoch', ylabel=ylabel)
            ax.set_xlim(1, epochs[-1])
            ax.grid(alpha=.22)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3, frameon=False)
    prefix = Path(a.out)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(prefix)+'.pdf', bbox_inches='tight')
    fig.savefig(str(prefix)+'.png', dpi=250, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {prefix}.pdf and {prefix}.png')

if __name__ == '__main__':
    main()
