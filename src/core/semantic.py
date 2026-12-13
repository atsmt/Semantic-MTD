"""Semantic / panoptic segmenters and their conversion to MTD segment sets.

MTD's segment-wise recovery assumes a label map that satisfies:

* labels are contiguous integers ``0..N-1`` (``n_seg = labels.max() + 1`` is used
  throughout ``core.segment``; a missing ID would give an empty segment whose
  centroid is undefined),
* every pixel is labelled (no void),
* each segment is spatially connected (the propagation graph is built over segment
  centroids; a disconnected segment has a meaningless centroid).

Panoptic models violate all three, so every backend goes through
:func:`clean_label_map`.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

VOID = -1


# ---------------------------------------------------------------------------
# Label-map utilities (model independent, unit tested)
# ---------------------------------------------------------------------------

def relabel_contiguous(labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Map arbitrary non-negative IDs to ``0..N-1``.

    Returns:
        new_labels: (H, W) int32.
        old_ids:    (N,) original ID of every new label.
    """
    old_ids, inv = np.unique(labels, return_inverse=True)
    return inv.reshape(labels.shape).astype(np.int32), old_ids


def fill_void(labels: np.ndarray, void: int = VOID) -> np.ndarray:
    """Assign every void pixel the label of its nearest non-void pixel."""
    mask = labels == void
    if not mask.any():
        return labels
    if mask.all():
        return np.zeros_like(labels)
    from scipy import ndimage

    _, (iy, ix) = ndimage.distance_transform_edt(mask, return_indices=True)
    return labels[iy, ix]


def split_connected_components(labels: np.ndarray, connectivity: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """Give every connected component of every label its own ID.

    Returns:
        comp_labels: (H, W) int32, contiguous.
        parent:      (N,) ID in *labels* each component came from.
    """
    out = np.empty(labels.shape, dtype=np.int32)
    parent = []
    nxt = 0
    for lab in np.unique(labels):
        mask = (labels == lab).astype(np.uint8)
        n, cc = cv2.connectedComponents(mask, connectivity=connectivity)
        sel = cc > 0
        out[sel] = cc[sel] - 1 + nxt
        parent.extend([lab] * (n - 1))
        nxt += n - 1
    return out, np.asarray(parent)


def merge_small_segments(labels: np.ndarray, min_area: int, max_passes: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """Merge segments smaller than *min_area* into the neighbour sharing the longest border.

    Args:
        labels: contiguous (H, W) label map.

    Returns:
        merged: contiguous (H, W) int32 label map.
        parent: (N_new,) the input label each output label corresponds to
                (the absorbing segment keeps its identity).
    """
    labels = labels.astype(np.int32, copy=True)
    if min_area <= 1:
        return relabel_contiguous(labels)

    H, W = labels.shape
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(max_passes):
        areas = np.bincount(labels.ravel())
        small = [l for l in np.argsort(areas) if 0 < areas[l] < min_area]
        if not small or (areas > 0).sum() <= 1:
            break
        changed = False
        for lab in small:
            ys, xs = np.nonzero(labels == lab)
            if ys.size == 0 or ys.size >= min_area:
                continue  # already absorbed / grown this pass
            y0, y1 = max(ys.min() - 1, 0), min(ys.max() + 2, H)
            x0, x1 = max(xs.min() - 1, 0), min(xs.max() + 2, W)
            crop = labels[y0:y1, x0:x1]
            m = (crop == lab).astype(np.uint8)
            ring = (cv2.dilate(m, kernel) > 0) & (m == 0)
            neigh = crop[ring]
            if neigh.size == 0:
                continue  # the segment is the whole image
            target = np.bincount(neigh).argmax()
            crop[m > 0] = target
            changed = True
        if not changed:
            break
    return relabel_contiguous(labels)


def clean_label_map(
    labels: np.ndarray,
    *,
    min_area: int = 0,
    split_components: bool = True,
    void: int = VOID,
) -> np.ndarray:
    """Turn any (panoptic / semantic / intersected) ID map into an MTD segment set.

    Steps: fill void → split into connected components → merge components smaller
    than *min_area* → relabel to ``0..N-1``.

    Args:
        labels:  (H, W) integer map; *void* marks unlabelled pixels.

    Returns:
        (H, W) int32 contiguous label map.
    """
    lab = fill_void(np.asarray(labels).astype(np.int64), void=void)
    if split_components:
        lab, _ = split_connected_components(lab)
    else:
        lab, _ = relabel_contiguous(lab)
    if min_area > 1:
        lab, _ = merge_small_segments(lab, min_area)
    return lab.astype(np.int32)


def intersect_label_maps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """ID map whose regions are the pairwise intersections of *a* and *b* (both ≥ 0)."""
    a = a.astype(np.int64)
    b = b.astype(np.int64)
    return a * (int(b.max()) + 1) + b


# ---------------------------------------------------------------------------
# Segmenters
# ---------------------------------------------------------------------------

_MODEL_CACHE: Dict[Tuple[str, str], "Mask2FormerSegmenter"] = {}


class Mask2FormerSegmenter:
    """Panoptic Mask2Former via Hugging Face ``transformers``.

    ``predict`` returns a panoptic ID map (void = -1).
    """

    def __init__(
        self,
        model_id: str = "facebook/mask2former-swin-large-ade-panoptic",
        device: Optional[str] = None,
        threshold: float = 0.5,
        mask_threshold: float = 0.5,
        overlap_mask_area_threshold: float = 0.8,
    ):
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_id = model_id
        self.threshold = threshold
        self.mask_threshold = mask_threshold
        self.overlap = overlap_mask_area_threshold
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(model_id).to(self.device).eval()

    @classmethod
    def get(cls, model_id: str, **kw) -> "Mask2FormerSegmenter":
        key = (model_id, repr(sorted(kw.items())))
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = cls(model_id, **kw)
        return _MODEL_CACHE[key]

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        import torch

        H, W = rgb.shape[:2]
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        res = self.processor.post_process_panoptic_segmentation(
            outputs,
            threshold=self.threshold,
            mask_threshold=self.mask_threshold,
            overlap_mask_area_threshold=self.overlap,
            label_ids_to_fuse=set(),          # explicit empty set: no fusing, no HF warning
            target_sizes=[(H, W)],
        )[0]
        pan = res["segmentation"].cpu().numpy().astype(np.int32)
        pan[pan <= 0] = VOID          # HF uses 0 (or -1 if nothing found) for void
        return pan


def _safe_key(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", key)


def predict_panoptic_cached(
    rgb: np.ndarray,
    cfg: Dict[str, Any],
    key: Optional[str] = None,
) -> np.ndarray:
    """Run (or load from ``cfg['cache_dir']``) the panoptic prediction for one image.

    The *raw* panoptic map is cached, so post-processing parameters (``min_area``,
    hybrid splitting, …) can be swept without re-running the network.
    """
    from utils.paths import resolve_from_root

    cache_dir = cfg.get("cache_dir")
    path = None
    if cache_dir and key:
        path = os.path.join(resolve_from_root(cache_dir), _safe_key(key) + ".npz")
        if os.path.isfile(path):
            return np.load(path)["pan"]

    seg = Mask2FormerSegmenter.get(
        cfg.get("model_id", "facebook/mask2former-swin-large-ade-panoptic"),
        threshold=float(cfg.get("threshold", 0.5)),
        mask_threshold=float(cfg.get("mask_threshold", 0.5)),
        overlap_mask_area_threshold=float(cfg.get("overlap_mask_area_threshold", 0.8)),
    )
    pan = seg.predict(rgb)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, pan=pan)
    return pan
