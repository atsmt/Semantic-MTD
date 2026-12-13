"""Comparative evaluation of MTD segment sets (superpixel vs semantic).

Every run uses the same pipeline (``run_kitti.process_one``); only the segment set
changes. Relative depth from Depth-Anything-V2 is cached per image, so all variants
see bit-identical relative depth, and sweeps only re-run the cheap MTD back end.

Usage
-----
    python run_eval.py --config configs/nyu_felzenszwalb.json
    python run_eval.py --config configs/nyu_m2f_ade.json --protocol np0.05 --limit 50
    python run_eval.py --config configs/nyu_felzenszwalb.json \
        --set algorithm.segmentation.felzenszwalb.scale=300 --tag felz_s300

Outputs (``output/eval/<tag>/``):
    per_image.csv   metrics + segment statistics + timings per frame
    summary.json    config, mean metrics, mean statistics, per-class MAE (NYUv2)
"""

import argparse
import copy
import csv
import json
import os
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from utils.paths import resolve_from_root, setup_dav2_import

setup_dav2_import()

from core.bilateral import RecursiveBilateralFilter
from core.metrics import METRIC_NAMES, calculate_depth_error, mean_metrics
from core.superpixels import compute_segments
from run_kitti import load_model, process_one
from utils.config import load_config


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def apply_overrides(cfg: dict, sets: list) -> dict:
    """Apply ``a.b.c=value`` overrides (value parsed as JSON when possible)."""
    cfg = copy.deepcopy(cfg)
    for s in sets or []:
        k, v = s.split('=', 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        node = cfg
        parts = k.split('.')
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = v
    return cfg


def build_dataset(cfg_data: dict, protocol: str, limit, split):
    t = cfg_data['type']
    if t == 'nyuv2':
        from datasets.nyuv2 import NYUv2Dataset
        return NYUv2Dataset(
            root=resolve_from_root(cfg_data.get('root', 'data/nyuv2')),
            split=split or cfg_data.get('split', 'test'),
            protocol=protocol or cfg_data.get('protocol', 'n500'),
            limit=limit or cfg_data.get('limit'),
            stride=cfg_data.get('stride', 1),
            eigen_crop=cfg_data.get('eigen_crop', True),
        )
    if t == 'kitti_dc':
        from datasets.kitti_dc import KITTIDCDataset
        return KITTIDCDataset(
            data_path=resolve_from_root(cfg_data['data_path']),
            remove_outliers=cfg_data.get('remove_outliers', True),
            do_flip=cfg_data.get('do_flip', False),
        )
    raise ValueError(f'Unsupported dataset type {t!r} (nyuv2 | kitti_dc)')


def segment_stats(seg: np.ndarray, sparse: np.ndarray, min_count: int) -> dict:
    n = int(seg.max()) + 1
    area = np.bincount(seg.ravel(), minlength=n)
    seeds = np.bincount(seg.ravel(), weights=(sparse > 0).ravel().astype(np.float64), minlength=n)
    seeded = seeds >= min_count
    return {
        'n_segments': n,
        'median_area': float(np.median(area)),
        'frac_seeded_segments': float(seeded.mean()),
        'frac_pixels_seeded': float(area[seeded].sum() / area.sum()),
        'seeds_per_seeded_segment': float(seeds[seeded].mean()) if seeded.any() else 0.0,
        'n_seeds': int((sparse > 0).sum()),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description='MTD segment-set evaluation')
    ap.add_argument('--config', required=True)
    ap.add_argument('--set', action='append', default=[], help='override, e.g. algorithm.use_dadp=true')
    ap.add_argument('--protocol', default=None, help='seed protocol (NYUv2): n500 | np0.05 | mtd …')
    ap.add_argument('--split', default=None, help='NYUv2 split (test | train)')
    ap.add_argument('--limit', type=int, default=None, help='evaluate only the first N frames')
    ap.add_argument('--tag', default=None, help='run name (default: config stem + protocol)')
    ap.add_argument('--out', default='output/eval')
    args = ap.parse_args()

    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(_HERE, args.config)
    cfg = apply_overrides(load_config(cfg_path), args.set)

    cfg_model, cfg_data, cfg_alg = cfg['model'], cfg['dataset'], cfg['algorithm']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    ds = build_dataset(cfg_data, args.protocol, args.limit, args.split)
    protocol = getattr(ds, 'protocol', 'native')
    split = getattr(ds, 'split', '')
    tag = args.tag or f"{os.path.splitext(os.path.basename(cfg_path))[0]}_{protocol}"
    out_dir = os.path.join(resolve_from_root(args.out), tag)
    os.makedirs(out_dir, exist_ok=True)
    n_frames = min(len(ds), args.limit) if args.limit else len(ds)
    print(f'Device: {device} | {cfg_data["type"]} {split} | {n_frames} frames | protocol {protocol} → {out_dir}')

    rel_cache = resolve_from_root(os.path.join(
        cfg.get('cache', {}).get('relative_depth_dir', 'output/cache/reldepth'),
        f"{cfg_data['type']}_{split}_{cfg_model['encoder']}_{cfg_model.get('input_size', 518)}",
    ))
    os.makedirs(rel_cache, exist_ok=True)

    model = None
    bf = cfg_alg.get('bilateral_filter', {})
    rbf = RecursiveBilateralFilter(
        iterations=bf.get('iterations', 1), spatial_sigma=bf.get('spatial_sigma', 0.05),
        color_sigma=bf.get('color_sigma', 0.001), kernel_size=bf.get('kernel_size', 7),
        min_depth=cfg_alg['min_depth'],
    ).to(device)

    seg_cfg = cfg_alg['segmentation']
    min_cnt = cfg_alg.get('segment_fitting', {}).get('min_count', 3)
    rows, errors = [], []
    cls_abs, cls_cnt = {}, {}

    for k in range(n_frames):
        rgb, sparse, gt, name = ds[k]
        if gt is None or gt.max() <= 0 or gt.shape == (60, 60):
            continue
        name = str(name).replace(os.sep, '_')

        # 1. Relative depth (cached)
        rel_path = os.path.join(rel_cache, f'{name}.npy')
        if os.path.isfile(rel_path):
            depth_rel = np.load(rel_path)
        else:
            if model is None:
                model = load_model(cfg_model, device)
            depth_rel = model.infer_image(rgb, input_size=cfg_model.get('input_size', 518)).astype(np.float32)
            np.save(rel_path, depth_rel)
        dr_norm = (depth_rel - depth_rel.min()) / (depth_rel.max() - depth_rel.min() + 1e-8)

        # 2. Segment set (timed separately from the MTD back end)
        gt_pan = ds.panoptic(k) if hasattr(ds, 'panoptic') else None
        t0 = time.perf_counter()
        seg = compute_segments(
            rgb, seg_cfg, key=f"{cfg_data['type']}_{split}_{name}",
            depth_rel=dr_norm, gt_labels=gt_pan,
        )
        t_seg = time.perf_counter() - t0

        # 3. MTD back end
        t0 = time.perf_counter()
        pred = process_one(
            rgb, sparse, cfg_alg, model, rbf, device,
            depth_rel=depth_rel, segments=seg,
        )
        t_mtd = time.perf_counter() - t0

        mask = ds.eval_mask(gt.shape) if hasattr(ds, 'eval_mask') else None
        err = calculate_depth_error(pred, gt, cfg_alg['min_depth'], cfg_alg['max_depth'], mask=mask)
        errors.append(err)
        row = {'name': name, **{m: err[m] for m in METRIC_NAMES},
               **segment_stats(seg, sparse, min_cnt), 't_seg_s': t_seg, 't_mtd_s': t_mtd}
        rows.append(row)

        # Per-class absolute error (GT semantic classes)
        if hasattr(ds, 'semantic'):
            lab = ds.semantic(k)
            v = (gt > 0) & (mask if mask is not None else True)
            ae = np.abs(np.clip(pred, cfg_alg['min_depth'], cfg_alg['max_depth'])
                        - np.clip(gt, cfg_alg['min_depth'], cfg_alg['max_depth']))
            s = np.bincount(lab[v], weights=ae[v])
            c = np.bincount(lab[v])
            for cid in np.nonzero(c)[0]:
                cls_abs[int(cid)] = cls_abs.get(int(cid), 0.0) + float(s[cid])
                cls_cnt[int(cid)] = cls_cnt.get(int(cid), 0) + int(c[cid])

        if (k + 1) % 25 == 0 or k == 0:
            m = mean_metrics(errors)
            print(f"[{k+1:4d}/{n_frames}] MAE={m['mae']:.4f} RMSE={m['rmse']:.4f} "
                  f"AbsRel={m['absrel']:.4f} d1={m['delta1']:.4f} | segs={row['n_segments']} "
                  f"seg {t_seg*1000:.0f} ms, mtd {t_mtd*1000:.0f} ms", flush=True)

    if not rows:
        print('No frames evaluated.')
        return

    with open(os.path.join(out_dir, 'per_image.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    stat_keys = [k for k in rows[0] if k not in METRIC_NAMES and k != 'name']
    summary = {
        'tag': tag, 'config': cfg, 'protocol': protocol, 'split': split, 'n_frames': len(rows),
        'metrics': mean_metrics(errors),
        'stats': {k: float(np.mean([r[k] for r in rows])) for k in stat_keys},
    }
    if cls_cnt:
        names_path = resolve_from_root(os.path.join(cfg_data.get('root', 'data/nyuv2'), 'class_names.json'))
        names = json.load(open(names_path)) if os.path.isfile(names_path) else None
        per_cls = sorted(cls_cnt, key=lambda c: -cls_cnt[c])
        summary['per_class_mae'] = [
            {'class_id': c, 'name': names[c] if names and c < len(names) else str(c),
             'pixels': cls_cnt[c], 'mae': cls_abs[c] / cls_cnt[c]}
            for c in per_cls[:40]
        ]
    with open(os.path.join(out_dir, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)

    m = summary['metrics']
    print('\n===== ' + tag + ' =====')
    print('  '.join(f'{k.upper()}={v:.4f}' for k, v in m.items()))
    print(f"segments/img={summary['stats']['n_segments']:.0f}  "
          f"seeded segs={summary['stats']['frac_seeded_segments']:.2f}  "
          f"t_seg={summary['stats']['t_seg_s']*1000:.0f} ms  t_mtd={summary['stats']['t_mtd_s']*1000:.0f} ms")


if __name__ == '__main__':
    main()
