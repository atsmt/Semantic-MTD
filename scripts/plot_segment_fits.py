"""Per-segment calibration scatter: relative depth d vs inverse-depth proxy ξ = κ/z.

Shows whether one affine map per segment is adequate (paper eq. 9-10) and how the
residuals are distributed, for the largest seeded segments of two segment sets.

    python scripts/plot_segment_fits.py --name 0000 --configs nyu_felzenszwalb nyu_m2f_ade --protocol np1.0

Requires a cached relative depth (run run_eval.py on the frame first).
Writes output/viz/fits_<name>.png.
"""

import argparse
import glob
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from core.superpixels import compute_segments
from utils.config import load_config
from datasets.nyuv2 import NYUv2Dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--configs', nargs='+', required=True)
    ap.add_argument('--protocol', default='np1.0', help='dense-ish seeds make the scatter readable')
    ap.add_argument('--split', default='test')
    ap.add_argument('--top', type=int, default=4, help='largest seeded segments to show per config')
    ap.add_argument('--out', default=os.path.join(ROOT, 'output', 'viz'))
    args = ap.parse_args()

    ds = NYUv2Dataset(os.path.join(ROOT, 'data', 'nyuv2'), args.split, args.protocol)
    k = ds.names.index(args.name)
    rgb, sparse, gt, _ = ds[k]
    rel = glob.glob(os.path.join(ROOT, 'output', 'cache', 'reldepth', f'nyuv2_{args.split}_*', f'{args.name}.npy'))
    if not rel:
        sys.exit('No cached relative depth for this frame: run run_eval.py on it first.')
    d = np.load(rel[0]); d = (d - d.min()) / (d.max() - d.min() + 1e-8)

    fig, axes = plt.subplots(len(args.configs), args.top, figsize=(3.4 * args.top, 3.2 * len(args.configs)), squeeze=False)
    for row, cname in zip(axes, args.configs):
        cfg = load_config(os.path.join(ROOT, 'src', 'configs', cname + '.json'))
        kappa = cfg['algorithm']['min_depth']
        seg = compute_segments(rgb, cfg['algorithm']['segmentation'], key=f'nyuv2_{args.split}_{args.name}',
                                  depth_rel=d, gt_labels=ds.panoptic(k))
        has = sparse > 0
        counts = np.bincount(seg[has], minlength=seg.max() + 1)
        for ax, sid in zip(row, np.argsort(-counts)[:args.top]):
            m = has & (seg == sid)
            x, y = d[m], kappa / sparse[m]
            a, b = np.polyfit(x, y, 1) if m.sum() >= 2 else (0, y.mean())
            res = y - (a * x + b)
            ax.scatter(x, y, s=4, alpha=0.6)
            xs = np.linspace(x.min(), x.max(), 10); ax.plot(xs, a * xs + b, 'r-', lw=1)
            ax.set_title(f'{cname} seg {sid}\nn={m.sum()} area={(seg == sid).sum()} '
                         f'rms res={np.sqrt(np.mean(res ** 2)):.4f}', fontsize=7)
            ax.set_xlabel('relative depth d', fontsize=7); ax.set_ylabel('ξ = κ / z', fontsize=7)
            ax.tick_params(labelsize=6)
            ins = ax.inset_axes([0.62, 0.08, 0.35, 0.3]); ins.hist(res, bins=20); ins.set_xticks([]); ins.set_yticks([])
    fig.tight_layout()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f'fits_{args.name}.png')
    fig.savefig(path, dpi=110)
    print(path)


if __name__ == '__main__':
    main()
