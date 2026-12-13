"""Depth evaluation metrics (MTD paper §4.1).

MAE, RMSE (metres), AbsRel, SqRel, SIlog (×100, as in KITTI), δ1/δ2/δ3
(fraction with max(pred/gt, gt/pred) < 1.25^i).
"""

import numpy as np
import torch

METRIC_NAMES = ['mae', 'rmse', 'absrel', 'sqrel', 'silog', 'delta1', 'delta2', 'delta3']
LOWER_IS_BETTER = {'mae': True, 'rmse': True, 'absrel': True, 'sqrel': True,
                   'silog': True, 'delta1': False, 'delta2': False, 'delta3': False}


def calculate_depth_error(
    estimated_depth,
    gt_depth,
    min_depth: float = 1e-3,
    max_depth: float = 80.0,
    mask=None,
) -> dict:
    """Compute depth metrics on pixels where ``gt_depth > 0`` (and *mask*, if given).

    Predictions and GT are clipped to ``[min_depth, max_depth]``.
    Returns a dict with every key of :data:`METRIC_NAMES` plus ``n`` (pixel count).
    """
    if isinstance(estimated_depth, torch.Tensor):
        estimated_depth = estimated_depth.cpu().numpy()
    if isinstance(gt_depth, torch.Tensor):
        gt_depth = gt_depth.cpu().numpy()

    valid = gt_depth > 0
    if mask is not None:
        valid &= mask
    if not valid.any():
        return {k: float('nan') for k in METRIC_NAMES} | {'n': 0}

    pred = np.clip(estimated_depth[valid].astype(np.float64), min_depth, max_depth)
    tgt  = np.clip(gt_depth[valid].astype(np.float64),        min_depth, max_depth)

    diff  = pred - tgt
    ratio = np.maximum(pred / tgt, tgt / pred)
    log_d = np.log(pred) - np.log(tgt)
    return {
        'mae':    float(np.mean(np.abs(diff))),
        'rmse':   float(np.sqrt(np.mean(diff ** 2))),
        'absrel': float(np.mean(np.abs(diff) / tgt)),
        'sqrel':  float(np.mean(diff ** 2 / tgt)),
        'silog':  float(np.sqrt(max(np.mean(log_d ** 2) - np.mean(log_d) ** 2, 0.0)) * 100),
        'delta1': float(np.mean(ratio < 1.25)),
        'delta2': float(np.mean(ratio < 1.25 ** 2)),
        'delta3': float(np.mean(ratio < 1.25 ** 3)),
        'n':      int(valid.sum()),
    }


def mean_metrics(errors: list) -> dict:
    """Per-image average of each metric (standard protocol), NaNs ignored."""
    return {k: float(np.nanmean([e[k] for e in errors])) for k in METRIC_NAMES if errors and k in errors[0]}


def print_metrics(errors: list, prefix: str = ""):
    """Print the mean of every metric over a list of per-image error dicts."""
    m = mean_metrics(errors)
    label = f"{prefix}: " if prefix else ""
    print(label + "  ".join(f"{k.upper()}={v:.4f}" for k, v in m.items()))
    return m
