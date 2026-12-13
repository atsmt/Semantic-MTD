"""Segment-set backends for the MTD pipeline (superpixels and semantic models)."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np

SEMANTIC_METHODS = ('mask2former', 'semantic_hybrid', 'label_map')


def compute_segments(
    rgb: np.ndarray,
    cfg: Dict[str, Any],
    *,
    key: Optional[str] = None,
    depth_rel: Optional[np.ndarray] = None,
    gt_labels: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute the MTD segment set selected by ``cfg['method']``.

    Args:
        rgb:       (H, W, 3) uint8 RGB image.
        cfg:       ``algorithm.segmentation`` block.
        key:       unique sample name; enables the panoptic disk cache.
        depth_rel: relative depth (used by ``semantic_hybrid`` adaptive split).
        gt_labels: ground-truth panoptic/semantic IDs (``label_map`` oracle).

    Returns:
        (H, W) int32 contiguous label map ``0..N-1``.

    Methods: ``felzenszwalb``, ``slic``, ``fast_slic``, ``opencv_lsc``, ``global``
    (one segment = global least squares), ``mask2former`` (Level 1),
    ``semantic_hybrid`` (Level 2), ``label_map`` (ground-truth labels, oracle).
    """
    from core.semantic import clean_label_map, relabel_contiguous

    method = cfg.get('method', 'felzenszwalb').lower()

    if method == 'global':
        return np.zeros(rgb.shape[:2], np.int32)

    if method == 'mask2former':
        c = _subcfg(cfg, 'mask2former')
        return _semantic_base(rgb, c, key)

    if method == 'label_map':
        if gt_labels is None:
            raise ValueError("segmentation.method='label_map' needs ground-truth labels from the dataset")
        c = _subcfg(cfg, 'label_map')
        lab = np.where(gt_labels > 0, gt_labels, -1)        # 0 = unlabelled in NYUv2
        return clean_label_map(lab, min_area=int(c.get('min_area', 0)))

    if method == 'semantic_hybrid':
        return _semantic_hybrid(rgb, cfg, key, depth_rel)

    seg = compute_superpixels(rgb, cfg)
    if cfg.get('force_connected', False):
        return clean_label_map(seg, min_area=0)
    seg, _ = relabel_contiguous(seg)
    return seg


def _semantic_base(rgb, c, key):
    """Mask2Former panoptic → cleaned MTD segment set."""
    from core.semantic import clean_label_map, predict_panoptic_cached

    pan = predict_panoptic_cached(rgb, c, key=key)
    return clean_label_map(
        pan,
        min_area=int(c.get('min_area', 200)),
        split_components=bool(c.get('split_components', True)),
    )


def _semantic_hybrid(rgb, cfg, key, depth_rel):
    """Level 2: semantic segments subdivided so each fits one calibration function.

    ``semantic_hybrid.mode``:
        ``intersect`` — semantic ∩ superpixels (``superpixel`` sub-block picks the method).
        ``adaptive``  — split only semantic segments that are too large
                         or span too much relative depth (SLIC inside the mask).
    """
    from core.semantic import clean_label_map, intersect_label_maps

    h = _subcfg(cfg, 'semantic_hybrid')
    base_cfg = dict(_subcfg(cfg, 'mask2former'))
    sem = _semantic_base(rgb, base_cfg, key)
    mode = h.get('mode', 'intersect')
    min_area = int(h.get('min_area', base_cfg.get('min_area', 200)))

    if mode == 'intersect':
        sp_cfg = dict(h.get('superpixel', {'method': 'felzenszwalb'}))
        sp = compute_superpixels(rgb, sp_cfg)
        return clean_label_map(intersect_label_maps(sem, sp), min_area=min_area)

    if mode == 'adaptive':
        return clean_label_map(_adaptive_split(rgb, sem, h, depth_rel), min_area=min_area)

    raise ValueError(f"Unknown semantic_hybrid.mode: {mode!r} (intersect | adaptive)")


def _adaptive_split(rgb, sem, h, depth_rel):
    """Split oversized semantic segments with SLIC restricted to the segment mask.

    A segment with area A and relative-depth spread R (Q95−Q5 of ``depth_rel``)
    is split into ``k = ceil(max(A/max_area, R/max_depth_range))``
    parts when k > 1. Output IDs are ``sem_id << 16 | part``.
    """
    from skimage.segmentation import slic

    max_area = float(h.get('max_area', 0) or 0)
    max_range = float(h.get('max_depth_range', 0) or 0)
    compactness = float(h.get('compactness', 10))
    max_parts = int(h.get('max_parts', 64))

    out = sem.astype(np.int64) << 16
    H, W = sem.shape
    for sid in range(int(sem.max()) + 1):
        mask = sem == sid
        area = int(mask.sum())
        if area == 0:
            continue
        k = 1.0
        if max_area > 0:
            k = max(k, area / max_area)
        if max_range > 0 and depth_rel is not None:
            q5, q95 = np.percentile(depth_rel[mask], [5, 95])
            k = max(k, (q95 - q5) / max_range)
        k = min(int(math.ceil(k)), max_parts)
        if k <= 1:
            continue
        ys, xs = np.nonzero(mask)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        parts = slic(
            rgb[y0:y1, x0:x1], n_segments=k, compactness=compactness,
            mask=mask[y0:y1, x0:x1], start_label=1, channel_axis=-1,
        )
        sub = out[y0:y1, x0:x1]
        m = mask[y0:y1, x0:x1]
        sub[m] = (np.int64(sid) << 16) | parts[m].astype(np.int64)
    return out


def compute_superpixels(rgb: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    """Run the superpixel method selected in the JSON ``segmentation`` block.

    Args:
        rgb: (H, W, 3) uint8 RGB image.
        cfg: ``algorithm.segmentation`` dict from the config file.

    Returns:
        (H, W) int32 label map; each connected superpixel shares one ID.

    Supported ``method`` values:
        - ``felzenszwalb``  (default) — scikit-image graph-based segmentation
        - ``fast_slic``     — [fast-slic](https://github.com/Algy/fast-slic) SLIC (CPU, very fast)
        - ``opencv_lsc``    — OpenCV ``ximgproc`` Linear Spectral Clustering (needs opencv-contrib)
    """
    method = cfg.get('method', 'felzenszwalb').lower()
    if method == 'felzenszwalb':
        return _felzenszwalb(rgb, cfg)
    if method == 'fast_slic':
        return _fast_slic(rgb, cfg)
    if method == 'opencv_lsc':
        return _opencv_lsc(rgb, cfg)
    if method == 'slic':
        return _skimage_slic(rgb, cfg)
    if method in SEMANTIC_METHODS or method == 'global':
        return compute_segments(rgb, cfg)
    raise ValueError(
        f"Unknown segmentation.method: {method!r}. Choose 'felzenszwalb', 'slic', "
        "'fast_slic', 'opencv_lsc', 'global', 'mask2former', 'semantic_hybrid' or 'label_map'."
    )


def _subcfg(cfg: Dict[str, Any], name: str) -> Dict[str, Any]:
    """Method-specific sub-dict; fall back to top-level keys for backward compatibility."""
    sub = cfg.get(name)
    if isinstance(sub, dict):
        merged = dict(cfg)
        merged.update(sub)
        return merged
    return cfg


def _felzenszwalb(rgb: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    from skimage import segmentation

    c = _subcfg(cfg, 'felzenszwalb')
    return segmentation.felzenszwalb(
        rgb,
        scale    = c.get('scale', 100),
        sigma    = c.get('sigma', 0.5),
        min_size = c.get('min_size', 50),
    ).astype(np.int32)


def _skimage_slic(rgb: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    """scikit-image SLIC (portable alternative to fast_slic; same knobs)."""
    from skimage.segmentation import slic

    c = _subcfg(cfg, 'slic')
    return slic(
        rgb,
        n_segments  = int(c.get('num_components', c.get('n_segments', 1600))),
        compactness = float(c.get('compactness', 10)),
        start_label = 0,
        channel_axis= -1,
    ).astype(np.int32)


def _fast_slic(rgb: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    c = _subcfg(cfg, 'fast_slic')
    num_components  = int(c.get('num_components', 1600))
    compactness     = float(c.get('compactness', 10))
    min_size_factor = float(c.get('min_size_factor', 0))
    use_avx2        = bool(c.get('use_avx2', True))

    try:
        if use_avx2:
            from fast_slic.avx2 import SlicAvx2
            slic = SlicAvx2(
                num_components=num_components,
                compactness=compactness,
                min_size_factor=min_size_factor,
            )
        else:
            from fast_slic import Slic
            slic = Slic(
                num_components=num_components,
                compactness=compactness,
                min_size_factor=min_size_factor,
            )
    except ImportError as e:
        raise ImportError(
            "fast_slic is required for segmentation.method='fast_slic'. "
            "Install with:  pip install fast_slic"
        ) from e

    labels = slic.iterate(rgb)
    return np.asarray(labels, dtype=np.int32)


def _opencv_lsc(rgb: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    import cv2

    if not hasattr(cv2, 'ximgproc'):
        raise ImportError(
            "opencv-contrib-python is required for segmentation.method='opencv_lsc'. "
            "Install with:  pip install opencv-contrib-python"
        )

    c = _subcfg(cfg, 'opencv_lsc')
    region_size = int(c.get('region_size', 20))
    ratio       = float(c.get('ratio', 0.075))
    iterations  = int(c.get('iterations', 1))

    # OpenCV LSC expects BGR uint8
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    sp  = cv2.ximgproc.createSuperpixelLSC(bgr, region_size=region_size, ratio=ratio)
    sp.iterate(iterations)
    return sp.getLabels().astype(np.int32)
