"""Export the NYUv2 labelled set (1449 frames) to per-frame files.

Inputs (download into data/nyuv2/raw/):
    nyu_depth_v2_labeled.mat  http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat
    splits.mat                http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat

Output (data/nyuv2/{train,test}/):
    <idx>_rgb.png        8-bit RGB, 480x640
    <idx>_depth.png      16-bit depth in millimetres (0 = invalid)
    <idx>_label.png      16-bit semantic class (894-class NYUv2 labelling, 0 = unlabelled)
    <idx>_instance.png   8-bit instance index within the class
plus data/nyuv2/class_names.json and data/nyuv2/splits.json.

Usage:
    python scripts/prepare_nyuv2.py [--root data/nyuv2] [--splits test train]
"""

import argparse
import json
import os

import cv2
import numpy as np


def read_names(f):
    names = []
    for ref in f['names'][0]:
        arr = np.asarray(f[ref]).ravel()
        names.append(''.join(chr(c) for c in arr))
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(os.path.dirname(__file__), '..', 'data', 'nyuv2'))
    ap.add_argument('--splits', nargs='+', default=['test', 'train'])
    args = ap.parse_args()

    import h5py
    from scipy.io import loadmat

    root = os.path.abspath(args.root)
    raw = os.path.join(root, 'raw')
    sp = loadmat(os.path.join(raw, 'splits.mat'))
    split_idx = {
        'train': (sp['trainNdxs'].ravel() - 1).tolist(),   # MATLAB 1-based
        'test':  (sp['testNdxs'].ravel() - 1).tolist(),
    }
    with open(os.path.join(root, 'splits.json'), 'w') as fh:
        json.dump(split_idx, fh)

    with h5py.File(os.path.join(raw, 'nyu_depth_v2_labeled.mat'), 'r') as f:
        with open(os.path.join(root, 'class_names.json'), 'w') as fh:
            json.dump(['unlabeled'] + read_names(f), fh, indent=0)

        images, depths = f['images'], f['depths']
        labels, instances = f['labels'], f['instances']
        for split in args.splits:
            out = os.path.join(root, split)
            os.makedirs(out, exist_ok=True)
            idxs = split_idx[split]
            for n, i in enumerate(idxs):
                stem = os.path.join(out, f'{i:04d}')
                if os.path.isfile(stem + '_instance.png'):
                    continue
                rgb = np.asarray(images[i]).transpose(2, 1, 0)          # (480, 640, 3)
                depth = np.asarray(depths[i]).T                          # metres
                label = np.asarray(labels[i]).T.astype(np.uint16)
                inst = np.asarray(instances[i]).T.astype(np.uint8)
                cv2.imwrite(stem + '_rgb.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                cv2.imwrite(stem + '_depth.png', np.round(depth * 1000).clip(0, 65535).astype(np.uint16))
                cv2.imwrite(stem + '_label.png', label)
                cv2.imwrite(stem + '_instance.png', inst)
                if (n + 1) % 100 == 0:
                    print(f'  {split}: {n + 1}/{len(idxs)}')
            print(f'{split}: {len(idxs)} frames → {out}')


if __name__ == '__main__':
    main()
