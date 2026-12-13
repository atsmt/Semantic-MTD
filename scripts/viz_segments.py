"""Overlay segment boundaries of several segment-set configs on the same image.

    python scripts/viz_segments.py --names 0000 0001 --configs nyu_felzenszwalb nyu_m2f_ade nyu_hybrid_adaptive
    python scripts/viz_segments.py --image assets/demo/example/image.jpg --configs demo

Writes output/viz/segments_<name>.png (one panel per config, title = config + #segments).
"""

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from skimage.segmentation import find_boundaries

from core.superpixels import compute_segments
from utils.config import load_config


def load_cfg(name):
    path = name if name.endswith('.json') else os.path.join(ROOT, 'src', 'configs', name + '.json')
    return load_config(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', nargs='+', required=True)
    ap.add_argument('--names', nargs='*', default=[], help='NYUv2 frame names, e.g. 0000')
    ap.add_argument('--split', default='test')
    ap.add_argument('--image', default=None, help='any RGB image instead of NYUv2 frames')
    ap.add_argument('--out', default=os.path.join(ROOT, 'output', 'viz'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    items = []
    if args.image:
        img = cv2.cvtColor(cv2.imread(os.path.join(ROOT, args.image) if not os.path.isabs(args.image) else args.image), cv2.COLOR_BGR2RGB)
        items.append((os.path.splitext(os.path.basename(args.image))[0], img, None, args.image))
    for n in args.names:
        d = os.path.join(ROOT, 'data', 'nyuv2', args.split)
        img = cv2.cvtColor(cv2.imread(os.path.join(d, f'{n}_rgb.png')), cv2.COLOR_BGR2RGB)
        lab = cv2.imread(os.path.join(d, f'{n}_label.png'), -1).astype(np.int64)
        inst = cv2.imread(os.path.join(d, f'{n}_instance.png'), -1).astype(np.int64)
        items.append((n, img, np.where(lab > 0, lab * 1000 + inst, 0), f'nyuv2_{args.split}_{n}'))

    for name, img, gt, key in items:
        fig, axes = plt.subplots(1, len(args.configs), figsize=(5 * len(args.configs), 4.2))
        axes = np.atleast_1d(axes)
        for ax, cname in zip(axes, args.configs):
            seg_cfg = load_cfg(cname)['algorithm']['segmentation']
            try:
                seg = compute_segments(img, seg_cfg, key=key, gt_labels=gt)
            except ValueError as e:
                ax.set_title(f'{cname}\n{e}', fontsize=7); ax.axis('off'); continue
            over = img.copy()
            over[find_boundaries(seg, mode='thick')] = (255, 255, 0)
            ax.imshow(over); ax.axis('off')
            ax.set_title(f'{cname}  ({seg.max() + 1} segments)', fontsize=9)
        fig.tight_layout()
        path = os.path.join(args.out, f'segments_{name}.png')
        fig.savefig(path, dpi=110); plt.close(fig)
        print(path)


if __name__ == '__main__':
    main()
