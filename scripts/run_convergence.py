#!/usr/bin/env python3
"""Run matched-seed Flickr8k spectral optimizer comparisons.
Example: python scripts/run_convergence.py --train data/features/train.pt --val data/features/val.pt --out results/convergence
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', required=True)
    p.add_argument('--val', required=True)
    p.add_argument('--out', default='results/convergence')
    p.add_argument('--trainer', default='scripts/train_flickr8k.py')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 456])
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr-muon', type=float, default=0.003)
    p.add_argument('--lr-kaon', type=float, default=0.003)
    p.add_argument('--lr-freon', type=float, default=0.003)
    p.add_argument('--freon-c', type=float, default=0.75)
    p.add_argument('--momentum', type=float, default=0.95)
    p.add_argument('--bias-lr', type=float, default=0.001)
    p.add_argument('--temperature', type=float, default=0.07)
    p.add_argument('--weight-decay', type=float, default=0.)
    p.add_argument('--force', action='store_true', help='Overwrite existing metrics for this configuration')
    a = p.parse_args()
    train, val, trainer = map(lambda s: Path(s).resolve(), (a.train, a.val, a.trainer))
    for path in (train, val, trainer):
        if not path.is_file():
            p.error(f'Missing file: {path}')
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(arguments=vars(a), train_sha256=sha256(train), val_sha256=sha256(val), trainer_sha256=sha256(trainer), python=sys.version)
    try:
        meta['git_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        meta['git_dirty'] = bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip())
    except (subprocess.CalledProcessError, OSError):
        meta['git_commit'] = 'unknown'
    try:
        import torch
        meta['torch'] = torch.__version__
        meta['cuda'] = torch.version.cuda
        meta['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    except ImportError:
        pass
    manifest = out / 'manifest.json'
    if manifest.exists() and not a.force:
        old = json.loads(manifest.read_text())
        for k in ('arguments','train_sha256','val_sha256','trainer_sha256'):
            if old.get(k) != meta.get(k):
                p.error(f'Existing manifest differs in {k}. Choose a new --out or pass --force.')
    manifest.write_text(json.dumps(meta, indent=2, default=str))
    for method in ('muon','kaon','freon'):
        for seed in a.seeds:
            run = out / f'{method}_seed{seed}'
            metrics = run / 'metrics.csv'
            if metrics.exists() and not a.force:
                import csv
                with metrics.open(newline='') as f:
                    rows = list(csv.DictReader(f))
                if rows and int(rows[-1]['epoch']) == a.epochs:
                    print(f'Skipping completed run: {run}', flush=True)
                    continue
                p.error(f'Partial run exists at {run}. Current trainer cannot resume; use --force to restart it.')
            cmd = [sys.executable, str(trainer), '--train', str(train), '--val', str(val), '--run-dir', str(run),
                   '--optimizer', method, '--seed', str(seed), '--epochs', str(a.epochs),
                   '--batch-size', str(a.batch_size), '--lr', str(getattr(a, f'lr_{method}')),
                   '--bias-lr', str(a.bias_lr), '--momentum', str(a.momentum),
                   '--temperature', str(a.temperature), '--weight-decay', str(a.weight_decay)]
            if method == 'freon':
                cmd.extend(['--freon-c', str(a.freon_c)])
            print('\n$', ' '.join(cmd), flush=True)
            with (out / f'{method}_seed{seed}.log').open('w') as f:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                for line in proc.stdout:
                    print(line, end='', flush=True)
                    f.write(line)
                code = proc.wait()
            if code:
                raise SystemExit(f'Failed: {method} seed={seed}, exit code {code}')
    print(f'Completed experiments in {out}', flush=True)

if __name__ == '__main__':
    main()
